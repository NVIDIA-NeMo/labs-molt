# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from OpenRLHF (https://github.com/OpenRLHF/OpenRLHF),
# Copyright (c) OpenRLHF contributors, licensed under the Apache License, Version 2.0.

from torch.utils.data import Dataset

from molt.utils.vlm_utils import should_expand_image_placeholder, split_image_placeholder


def preprocess_data(
    data,
    input_key="input",
    label_key=None,
    apply_chat_template=None,
    prerender=True,
    expand_image_placeholder: bool = False,
    tools=None,
):
    # Verifier ground-truth answer for RL reward computation (empty if no label_key).
    label = "" if label_key is None else data[label_key]
    prompt = data[input_key]

    if not apply_chat_template:
        # Completion-style data: a plain pre-rendered string, fed verbatim (step runner only —
        # chat agents require --data.apply_chat_template). A messages list here means chat data
        # without the flag: refuse loudly instead of training on untemplated text.
        if isinstance(prompt, list):
            raise ValueError("Dataset rows are chat messages: pass --data.apply_chat_template.")
        return prompt, label

    chat = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    if not prerender:
        # Chat-agent path: the chat server renders the messages (see Runner.PRERENDER_PROMPT).
        return chat, label

    if expand_image_placeholder:
        # Datasets store user content as one string `"<image>\nproblem"`. Templates that iterate
        # structured content (Qwen-VL) need it split into `[{"type": "image"}, {"type": "text", ...}]`;
        # the others match on the literal `<image>`, so their content passes through verbatim.
        chat = [split_image_placeholder(msg) for msg in chat]
    # The chat template renders `tools` (OpenAI function-call schemas) into the preamble that
    # teaches the model its native tool-call format.
    kwargs = {"tools": tools} if tools else {}
    prompt = apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **kwargs)
    return prompt, label


class PromptDataset(Dataset):
    """
    Dataset for policy RL prompts.

    Args:
        dataset: prompt dataset
        tokenizer: tokenizer for the actor model
        strategy: training strategy; supplies the ``args.data`` column keys
        prerender: render the chat template here (step runner) or hand the raw
            messages through for the chat server to render (chat runner);
            derived from ``Runner.PRERENDER_PROMPT``
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        strategy,
        prerender=True,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.tokenizer = tokenizer
        self.prerender = prerender

        # Rows are rendered on demand in __getitem__: the Arrow dataset stays memory-mapped, so a
        # multi-million-row multimodal corpus costs no RAM here and only sampled rows are rendered.
        self.dataset = dataset
        data_args = self.strategy.args.data
        self.input_key = data_args.input_key
        self.label_key = data_args.label_key
        self.tools_key = data_args.tools_key
        self.image_key = data_args.image_key
        self.apply_chat_template = self.tokenizer.apply_chat_template if data_args.apply_chat_template else None
        self.expand_image_placeholder = should_expand_image_placeholder(self.tokenizer)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        tools = data.get(self.tools_key) if self.tools_key else None
        prompt, label = preprocess_data(
            data,
            self.input_key,
            self.label_key,
            self.apply_chat_template,
            prerender=self.prerender,
            expand_image_placeholder=self.expand_image_placeholder,
            tools=tools,
        )
        return data.get("datasource", "default"), prompt, label, data.get(self.image_key, None), tools

    def collate_fn(self, item_list):
        datasources, prompts, labels, images, tools = map(list, zip(*item_list))
        return datasources, prompts, labels, images, tools
