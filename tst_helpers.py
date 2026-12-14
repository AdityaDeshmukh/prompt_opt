from typing import Tuple
from tst_data_utils import (TextStyleTransferDataset,
                            load_text_style_transfer_dataset,
                            load_summarization_dataset)
from omegaconf import DictConfig

def make_text_style_transfer_datasets(
        config: "DictConfig") -> Tuple[TextStyleTransferDataset]:
    if config.get('task_type', 'tst') == 'summarization':
        # E4: sources are articles; the reference summaries ride in the
        # target_labels slot, which only the score module reads
        data_dict = {}
        for split in ['train', 'dev', 'test']:
            articles, refs = load_summarization_dataset(
                config.dataset, split, config.base_path, config.max_size)
            data_dict[split] = TextStyleTransferDataset(articles, refs)
        return data_dict['train'], data_dict['dev'], data_dict['test']
    assert config.direction in ['0_to_1', '1_to_0']
    label = int(config.direction[0])
    data_dict = {}
    for split in ['train', 'dev', 'test']: 
        # Hack - Only use 16 examples for Yelp validation to save time
        if config.dataset == "yelp" and split == 'dev': 
            max_size = 10
        else: 
            max_size = config.max_size

        source_texts, target_labels = load_text_style_transfer_dataset(
            config.dataset, label, split,
            config.dataset_seed, config.base_path, max_size,
            config.max_length, config.max_length_tokenizer)
        # v6 tasks: the classifier's own name for the target style
        if config.get('style_target_label', None):
            target_labels = [config.style_target_label] * len(source_texts)
        tst_dataset = TextStyleTransferDataset(source_texts, target_labels)
        data_dict[split] = tst_dataset

    return data_dict['train'], data_dict['dev'], data_dict['test']


def load_text_style_transfer_test_data(config: "DictConfig"): 
    label = int(config.direction[0])
    source_texts, target_labels = load_text_style_transfer_dataset(
        config.dataset, label, 'test',
        config.dataset_seed, config.base_path, config.max_size,
        config.max_length, config.max_length_tokenizer)
    
    if config.dataset == 'yelp': # Separate human-written reference
        ref_texts, _ = load_text_style_transfer_dataset(
            config.dataset, label, 'ref', 
            config.dataset_seed, config.base_path, None, 
            None, None)
    elif config.dataset == 'shakespeare': # Opposite test data are references
        target_label = int(config.direction[1])
        ref_texts, _ = load_text_style_transfer_dataset(
            config.dataset, target_label, 'test',
            config.dataset_seed, config.base_path, None,
            None, None)

    return source_texts, target_labels, ref_texts

# Key: (dataset, dataset_seed, split)
style_classifier_dict = {
    ('yelp', None, 'train'): './style_classifiers/yelp-bert-base-uncased-train/',
    ('yelp', None, 'test'): './style_classifiers/yelp-bert-base-uncased-test/',
    ('shakespeare', 0, 'train'): './style_classifiers/shakespeare-bert-base-uncased-train-100-0/',
    ('shakespeare', 1, 'train'): './style_classifiers/shakespeare-bert-base-uncased-train-100-1/',
    ('shakespeare', 2, 'train'): './style_classifiers/shakespeare-bert-base-uncased-train-100-2/',
    ('shakespeare', None, 'test'): './style_classifiers/shakespeare-bert-base-uncased-test-all/'}
def get_style_classifier(
    split: str, 
    config: "DictConfig"
) -> str: 
    # E4 (task_type=summarization) has no style classifier
    if config.get('task_type', 'tst') == 'summarization':
        return None
    # v6 tasks name their classifier explicitly (an HF id or a local path); the
    # same classifier is used for training and evaluation, as for Yelp
    if config.get('style_classifier_path', None):
        return config.style_classifier_path
    dataset_seed = config.dataset_seed if split != 'test' else None
    return style_classifier_dict[(config.dataset, dataset_seed, split)]
