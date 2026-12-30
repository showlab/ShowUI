import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image

from data.dset_mind2web import Mind2WebDataset
from prepare import hf_mind2web


class Mind2WebHistoryTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        images = self.root / 'Mind2Web' / 'images'
        images.mkdir(parents=True)
        self.metadata = images.parent / 'metadata'
        self.metadata.mkdir()
        episode = {
            'annotation_id': 'task', 'confirmed_task': 'Choose a link',
            'website': 'site', 'domain': 'test', 'subdomain': 'test',
            'actions': [], 'action_reprs': [],
        }
        for uid, width in [('first', 100), ('second', 200), ('current', 400)]:
            Image.new('RGB', (width, 100)).save(images / f'task-{uid}.jpg')
            episode['actions'].append({
                'action_uid': uid, 'operation': {'op': 'CLICK'},
                'bbox': {'x': 40, 'y': 10, 'width': 20, 'height': 20},
            })
            episode['action_reprs'].append(f'[link] {uid} -> CLICK')
        (self.metadata / 'mind2web_data_test.json').write_text(json.dumps([episode]))
        with patch.multiple(hf_mind2web, imgs_dir=images, anno_dir=self.metadata):
            hf_mind2web.data_transform('test')

    def prompt(self, mode, count):
        processor = Mock(return_value={
            'input_ids': torch.zeros(1, 1), 'image_grid_thw': [], 'pixel_values': []
        })
        processor.tokenizer.return_value = {'input_ids': [1]}
        processor.image_processor.min_pixels = 4 * 28 * 28
        processor.image_processor.max_pixels = 64 * 28 * 28
        dataset = Mind2WebDataset(
            str(self.root), 'mind2web', 'hf_test', processor, inference=True,
            args_dict={'num_history': count, 'interleaved_history': mode},
        )
        dataset[-1]
        messages = processor.apply_chat_template.call_args.args[0]
        return messages[0]['content'][2:]

    def test_text_history_uses_matching_label_and_previous_screen_size(self):
        action, current = self.prompt('tttt', 1)
        self.assertEqual(ast.literal_eval(action['text']),
                         {'action': 'CLICK', 'value': 'second', 'position': [0.25, 0.2]})
        self.assertEqual(Path(current['image']).name, 'task-current.jpg')

    def test_interleaved_history_uses_previous_images_in_order(self):
        blocks = self.prompt('vtvt', 2)
        self.assertEqual([Path(b['image']).name for b in blocks[::2]],
                         ['task-first.jpg', 'task-second.jpg', 'task-current.jpg'])
        self.assertEqual([ast.literal_eval(b['text'])['value'] for b in blocks[1::2]],
                         ['first', 'second'])

    def test_history_when_only_the_current_row_is_kept(self):
        metadata = self.metadata / 'hf_test.json'
        metadata.write_text(json.dumps(json.loads(metadata.read_text())[-1:]))
        action, _ = self.prompt('tttt', 1)
        self.assertEqual(ast.literal_eval(action['text'])['position'], [0.25, 0.2])
