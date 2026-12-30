import os
import re
import pdb
import json
import random

import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import sys
sys.path.append('.')
from data.template import mind2web_to_qwen, batch_add_answer
from qwen_vl_utils import process_vision_info

def get_value(step_repr):
    pattern = r'\]\s+(.*?)\s+->'
    match = re.search(pattern, step_repr)
    if match:
        return match.group(1)
    else:
        return None

def get_answer(sample, step, step_repr):
    image = sample['img_url']
    image_size = sample['img_size']
    task = sample['task']

    action_type = step['operation']['op']
    if action_type != 'TYPE':
        element = get_value(step_repr)
    else:
        element = step['operation']['value']
    bbox = step['bbox']
    point_x = bbox["x"] + (bbox["width"] / 2)
    point_y = bbox["y"] + (bbox["height"] / 2)
    click_point = [point_x / image_size[0], point_y / image_size[1]]
    click_point = [round(item, 2) for item in click_point]
    answer = {'action': action_type, 'value': element, 'position': click_point}
    return answer

def get_history(sample, num_history, interleaved_history='tttt'):
    if num_history == 0:
        return None
    step_history = sample['step_history']
    repr_history = sample['repr_history']
    action_history = []
    action_prefix = []
    for i, (step, step_repr) in enumerate(zip(step_history[-num_history:], repr_history[-num_history:]), start=1):
        action = get_answer(sample, step, step_repr)
        if interleaved_history == 'vvtt':
            action_prefix.append(f'Step{i}: <|image_{i+1}|>')
        elif interleaved_history == 'ttvv':
            action_prefix.append(f'Step{i}: {action}')

        if interleaved_history in ['tttt', 'vvtt']:
            action_history.append(f'Step{i}: {action}')
        elif interleaved_history in ['vvvv', 'ttvv']:
            action_history.append(f'Step{i}: <|image_{i+1}|>')
        elif interleaved_history == 'vtvt':
            action_history.append(f'Step{i}: <|image_{i+1}|> {action}')
        elif interleaved_history == 'tvtv':
            action_history.append(f'Step{i}: {action} <|image_{i+1}|>')
    tmp_prev = '; '.join(action_prefix)
    tmp_post = '; '.join(action_history)
    tmp = tmp_prev + '; ' + tmp_post if tmp_prev != '' else tmp_post
    return tmp

class Mind2WebDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dir,
        dataset,
        json_data,
        processor,
        inference=False,
        args_dict={},
    ):
        self.processor = processor
        self.min_pixels = processor.image_processor.min_pixels
        self.max_pixels = processor.image_processor.max_pixels
        self.inference = inference

        self.base_image_dir = os.path.join(dataset_dir, 'Mind2Web')
        META_DIR = os.path.join(self.base_image_dir, "metadata")
        self.IMG_DIR = os.path.join(self.base_image_dir, "images")
        with open(os.path.join(META_DIR, "{}.json".format(json_data))) as f:
            self.json_data = json.load(f)

        self.samples_per_epoch = args_dict.get('samples_per_epoch', 1)

        META_DIR = os.path.join(self.base_image_dir, "metadata")
        self.IMG_DIR = os.path.join(self.base_image_dir, "images")
        with open(os.path.join(META_DIR, "{}.json".format(json_data))) as f:
            self.json_data = json.load(f)
        self.num_turn = args_dict.get('num_turn', 0)
        self.num_history = args_dict.get('num_history', 0)
        # A previous click must be normalized against its own screenshot.
        self._image_sizes = {row['img_url']: row['img_size'] for row in self.json_data} if self.num_history else {}
        self.interleaved_history = args_dict.get('interleaved_history', 'tttt')
        assert self.interleaved_history in ['tttt', 'vvvv', 'vtvt']
        self.random_sample = args_dict.get('random_sample', False)

        self.vis_start = self.processor.tokenizer('<|vision_start|>')['input_ids']
        self.vis_end = self.processor.tokenizer('<|vision_end|>')['input_ids']
        print(f"Dataset: Mind2Web; Split: {json_data}; # samples: {len(self.json_data)}")

    def __len__(self):
        # inference
        if self.inference:
            return len(self.json_data)

        # training
        if self.random_sample:
            return self.samples_per_epoch
        else:
            return len(self.json_data)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        # Normalize colors
        x = (x - self.pixel_mean) / self.pixel_std

        # Pad
        h, w = x.shape[-2:]
        padh = self.img_size - h
        padw = self.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def _history_steps(self, sample, num_history):
        if num_history == 0:
            return
        steps = sample['step_history']
        for i in range(max(0, len(steps) - num_history), len(steps)):
            step = steps[i]
            if 'step' in step:
                yield step
                continue

            # prepare/hf_mind2web.py stores raw actions and their descriptions separately.
            filename = f"{sample['annot_id']}-{step['action_uid']}.jpg"
            if filename not in self._image_sizes:
                # A subset of the metadata may omit the row for a previous screenshot.
                with Image.open(os.path.join(self.IMG_DIR, filename)) as image:
                    self._image_sizes[filename] = image.size
            yield {
                'step': step,
                'step_repr': sample['repr_history'][i],
                'img_url': filename,
                'img_size': self._image_sizes[filename],
                'task': sample['task'],
            }

    def append_history_image(self, sample, num_history, image_list, url_only=False):
        for step in self._history_steps(sample, num_history):
            image_path = os.path.join(self.IMG_DIR, step["img_url"])
            if url_only:
                image_list.append(image_path)
            else:
                image_list.append(Image.open(image_path).convert("RGB"))
        return image_list

    def get_history_qwen(self, image_list, sample, num_history, interleaved_history='tttt', decay_factor=1):
        # last one is the current image, past are the history
        curr_image = image_list[-1]
        curr_dict = [{'type': 'image', 'image': curr_image, 'min_pixels': self.min_pixels, 'max_pixels': self.max_pixels}]
        if num_history == 0 or sample['step_history'] == []:
            assert len(image_list) == 1
            return curr_dict

        action_history = []
        action_prefix = []
        for i, step in enumerate(self._history_steps(sample, num_history)):
            action = get_answer(step, step['step'], step['step_repr'])
            max_pixels = max(self.min_pixels, self.max_pixels * decay_factor ** (num_history - i))
            if interleaved_history == 'vvtt':
                action_prefix.append({"type": "image", "image": image_list[i], "min_pixels": self.min_pixels, "max_pixels": max_pixels})
            elif interleaved_history == 'ttvv':
                action_prefix.append({"type": "text", "text": f'{action}'})

            if interleaved_history in ['tttt', 'vvtt']:
                action_history.append({"type": "text", "text": f'{action}'})
            elif interleaved_history in ['vvvv', 'ttvv']:
                action_history.append({"type": "image", "image": image_list[i], "min_pixels": self.min_pixels, "max_pixels": max_pixels})
            elif interleaved_history == 'vtvt':
                action_history.append({"type": "image", "image": image_list[i], "min_pixels": self.min_pixels, "max_pixels": max_pixels})
                action_history.append({"type": "text", "text": f'{action}'})
            elif interleaved_history == 'tvtv':
                action_history.append({"type": "text", "text": f'{action}'})
                action_history.append({"type": "image", "image": image_list[i], "min_pixels": self.min_pixels, "max_pixels": max_pixels})
        tmp = action_prefix + action_history + curr_dict
        return tmp

    def __getitem__(self, idx):
        return self.get_sample(idx)

    def activate_history_labels(self, input_ids: torch.Tensor, labels: torch.Tensor, vis_end: list, vis_start: list):
        # for streaming training;
        # we replace the labels where satisfy <|vision_end|>xxx<|vision_start|> with the input_ids that satisfy the same position;
        assert input_ids.shape == labels.shape, "input_ids and labels must have the same shape"
        
        L = input_ids.shape[1]
        vis_end_len = len(vis_end)
        vis_start_len = len(vis_start)
        
        i = 0
        while i <= L - (vis_end_len + vis_start_len):
            if torch.equal(input_ids[0, i:i+vis_end_len], torch.tensor(vis_end)):
                for j in range(i + vis_end_len, L - vis_start_len + 1):
                    if torch.equal(input_ids[0, j:j+vis_start_len], torch.tensor(vis_start)):
                        labels[0, i+vis_end_len:j] = input_ids[0, i+vis_end_len:j]
                        i = j + vis_start_len - 1
                        break
            i += 1
        return labels

    def get_sample(self, idx):
        if not self.inference and self.random_sample:
            idx = random.randint(0, len(self.json_data) - 1)
        idx = idx % len(self.json_data)

        item = self.json_data[idx]
        if 'img_url' in item.keys():
            image_path = os.path.join(self.IMG_DIR, item["img_url"])
            image_list = [image_path]
        else:
            image_path = ""
            image_list = None
        item['img_url_abs'] = image_path

        if self.interleaved_history in ['vvvv', 'vvtt', 'ttvv', 'vtvt', 'tvtv']:
            image_list = self.append_history_image(item, self.num_history, image_list, url_only=True)
        image_list.append(image_list.pop(0))

        task = item['task']
        answer_dict = get_answer(item, item['step'], item['step_repr'])
        action_history = self.get_history_qwen(image_list, item, self.num_history, self.interleaved_history) # if item['step_history'] != [] else image_list

        item['anno_id'] = idx
        item['answer'] = answer_dict

        source = mind2web_to_qwen(task, action_history, None)

        prompt = self.processor.apply_chat_template(source, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(source)

        data_dict_q = self.processor(text=[prompt], images=image_inputs, videos=video_inputs, return_tensors="pt",
                                        training=not self.inference)

        if self.inference:
            if 'labels' not in data_dict_q:
                data_dict_q['labels'] = data_dict_q['input_ids']

            data_dict = dict(
                input_ids=data_dict_q["input_ids"][0],
                image_sizes=data_dict_q["image_grid_thw"],
                pixel_values=data_dict_q["pixel_values"],
                labels=data_dict_q["input_ids"][0],
            )

            # Prepare elements for ShowUI
            for key in ['select_mask', 'patch_pos', 'patch_assign', 'patch_assign_len']:
                if key in data_dict_q:
                    data_dict[key] = data_dict_q[key]

            return (
                data_dict,
                item,
        )
        data_dict_qa, answer = batch_add_answer(data_dict_q, answer_dict, self.processor)

        if self.num_turn > 1:
            data_dict_qa["labels"] = self.activate_history_labels(data_dict_qa["input_ids"], data_dict_qa["labels"], self.vis_end, self.vis_start)

        data_dict = dict(
            input_ids=data_dict_qa["input_ids"][0],
            pixel_values=data_dict_qa["pixel_values"],
            image_sizes=data_dict_q["image_grid_thw"],
            labels=data_dict_qa["labels"][0],
        )

        # Prepare elements for ShowUI
        for key in ['select_mask', 'patch_pos', 'patch_assign', 'patch_assign_len']:
            if key in data_dict_q:
                data_dict[key] = data_dict_q[key]
        
        return (
            data_dict,
            item,
        )

if __name__ == '__main__':
    from model.showui.processing_showui import ShowUIProcessor
    from model.showui.modeling_showui import ShowUIForConditionalGeneration

    processor = ShowUIProcessor.from_pretrained(
                                            "Qwen/Qwen2-VL-2B-Instruct", 
                                            min_pixels=1024*28*28, 
                                            max_pixels=1024*28*28,
                                            model_max_length=4096,
                                            uigraph_train=False, uigraph_test=False,
                                            uigraph_diff=1,  uigraph_rand=False,
                                            uimask_pre=True, uimask_ratio=1, uimask_rand=False
                                            )

    dataset = Mind2WebDataset(
        "/blob/v-lqinghong/data/GUI_database",
        "mind2web",
        "hf_train",
        processor,
        inference=False,
        args_dict={'num_history': 2, 'interleaved_history': 'tttt'}
    )

    for i in range(len(dataset)):
        data = dataset.__getitem__(i)
        data_size = str(data[1]['img_size'])
        print(i, len(data[0]['input_ids']), data[0]['patch_assign_len'], data[0]['select_mask'].sum())