# 用于对原始训练数据做5折拆分，同时mining hard negative，准备label，未做jsonl；同时用于对extra数据mining hard negative

EXTRA_DATA = False
path_prefix = "eedi-mining-misconceptions-in-mathematics"
model_path = "Qwen2.5-14B-Instruct"
lora_path="none"
device = 'cuda:0'

from tqdm.auto import tqdm
from bs4 import BeautifulSoup
import gc
import pandas as pd
import pickle
import sys
import numpy as np
from tqdm.autonotebook import trange
from sklearn.model_selection import GroupKFold
import json
import torch
from numpy.linalg import norm
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel,BitsAndBytesConfig, AutoModelForCausalLM
from peft import (
    LoraConfig,
    get_peft_model,
)
import json
import copy
import warnings
import os
warnings.filterwarnings('ignore')
from threading import Thread
import ast
import re
import numpy as np



def apk(actual, predicted, k=25):
    """
    Computes the average precision at k.
    
    This function computes the average prescision at k between two lists of
    items.
    
    Parameters
    ----------
    actual : list
             A list of elements that are to be predicted (order doesn't matter)
    predicted : list
                A list of predicted elements (order does matter)
    k : int, optional
        The maximum number of predicted elements
        
    Returns
    -------
    score : double
            The average precision at k over the input lists
    """
    
    if not actual:
        return 0.0

    if len(predicted)>k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i,p in enumerate(predicted):
        # first condition checks whether it is valid prediction
        # second condition checks if prediction is not repeated
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i+1.0)

    return score / min(len(actual), k)

def mapk(actual, predicted, k=25):
    """
    Computes the mean average precision at k.
    
    This function computes the mean average prescision at k between two lists
    of lists of items.
    
    Parameters
    ----------
    actual : list
             A list of lists of elements that are to be predicted 
             (order doesn't matter in the lists)
    predicted : list
                A list of lists of predicted elements
                (order matters in the lists)
    k : int, optional
        The maximum number of predicted elements
        
    Returns
    -------
    score : double
            The mean average precision at k over the input lists
    """
    
    return np.mean([apk(a,p,k) for a,p in zip(actual, predicted)])


def batch_to_device(batch, target_device):
    """
    send a pytorch batch to a device (CPU/GPU)
    """
    for key in batch:
        if isinstance(batch[key], Tensor):
            batch[key] = batch[key].to(target_device)
    return batch

def last_token_pool(last_hidden_states: Tensor,
                    attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery: {query}'

def inference(df, model, tokenizer, device):
    batch_size = 8
    max_length = 512
    sentences = list(df['query_text'].values)
    pids = list(df['order_index'].values)
    all_embeddings = []
    length_sorted_idx = np.argsort([-len(sen) for sen in sentences])
    sentences_sorted = [sentences[idx] for idx in length_sorted_idx]
    for start_index in trange(0, len(sentences), batch_size, desc="Batches", disable=False):
        sentences_batch = sentences_sorted[start_index: start_index + batch_size]
        features = tokenizer(sentences_batch, max_length=max_length, padding=True, truncation=True,
                             return_tensors="pt")
        features = batch_to_device(features, device)
        with torch.no_grad():
            outputs = model(**features, output_hidden_states=True)
            # print(outputs)
            embeddings = last_token_pool(outputs.hidden_states[-1], features['attention_mask'])
            # embeddings = last_token_pool(outputs['sentence_embeddings'], features['attention_mask'])
            
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            embeddings = embeddings.detach().cpu().numpy().tolist()
        all_embeddings.extend(embeddings)

    all_embeddings = [np.array(all_embeddings[idx]).reshape(1, -1) for idx in np.argsort(length_sorted_idx)]

    sentence_embeddings = np.concatenate(all_embeddings, axis=0)
    result = {pids[i]: em for i, em in enumerate(sentence_embeddings)}
    return result
    

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, device_map = 'auto')
if lora_path!="none":
    tokenizer = AutoTokenizer.from_pretrained(lora_path.replace("/adapter.bin",""))
    config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        lora_dropout=0.05,  # Conventional
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    d = torch.load(lora_path, map_location=model.device)
    model.load_state_dict(d, strict=False)
    model = model.merge_and_unload()
model = model.eval()

# task_description = 'Act as an expert tutor and retrieve the misconception according to the incorrect answer.'
task_description = 'Given a math question and a misconcepte incorrect answer, please retrieve the most accurate reason for the misconception.'


if EXTRA_DATA:
    extra1 = pd.read_csv('data/72b_choice_extra_q75_from_best_25_same_as_GPT_without_500.csv')
    # extra2 = pd.read_csv('data/Qwen14b_ins_recall_100_res_20241118_less_q25_clean_id.csv')
    # extra = pd.concat([extra1, extra2], ignore_index=True)
    # extra = extra.drop_duplicates()
    extra1.reset_index(drop=True, inplace=True)
    tra = extra1.fillna("nan")
    # tra = tra.iloc[:100]
    print(tra.shape)
else:
    tra = pd.read_csv(f"{path_prefix}/train.csv")
    tra = tra.fillna("nan")
    # tra = tra.iloc[:100]
    tra.reset_index(drop=True, inplace=True)
    print(tra.shape)
    
misconception_mapping = pd.read_csv(f"{path_prefix}/misconception_mapping.csv")


train_data = []
df_label = {}

if EXTRA_DATA:
    for _, row in tra.iterrows():
        if row[f"MisconceptionId"]!="nan":
            real_answer_id = row['CorrectAnswer']
            answer_id = row['answer_name']
            real_text = row[f'Answer{real_answer_id}Text']
            query_text =f"###question###:{row['SubjectName']}-{row['ConstructName']}-{row['QuestionText']}\n###Correct Answer###:{real_text}\n###Misconcepte Incorrect answer###:{row[f'Answer{answer_id}Text']}"
            row['query_text'] = get_detailed_instruct(task_description,query_text)
            row['answer_id'] = row[f"MisconceptionId"]
            row['rerank_query_text'] = query_text
            train_data.append(copy.deepcopy(row)) 
    train_df = pd.DataFrame(train_data)
    train_df['order_index'] = list(range(len(train_df)))
    print("length of train_df:", len(train_df))
else:
    for _,row in tra.iterrows():
        for c in ['A','B','C','D']:
            if (row.CorrectAnswer!=c) & (row[f"Misconception{c}Id"]!="nan"):
                # print(row[f"Misconception{c}Id"])
                real_answer_id = row['CorrectAnswer']
                real_text = row[f'Answer{real_answer_id}Text']
                query_text =f"###question###:{row['SubjectName']}-{row['ConstructName']}-{row['QuestionText']}\n###Correct Answer###:{real_text}\n###Misconcepte Incorrect answer###:{row[f'Answer{c}Text']}"
                row['query_text'] = get_detailed_instruct(task_description,query_text)
                row['answer_id'] = row[f"Misconception{c}Id"]
                row['rerank_query_text'] = query_text
                row["QuestionId_Answer"] = f"{row.QuestionId}_{c}"
                train_data.append(copy.deepcopy(row))
                df_label[f"{row.QuestionId}_{c}"] = [int(row[f"Misconception{c}Id"])]
    df_label = pd.DataFrame([df_label]).T.reset_index()
    df_label.columns = ["QuestionId_Answer", "GT_MisconceptionId"]
    df_label.to_csv("label.csv", index=False)

train_df = pd.DataFrame(train_data)
train_df['order_index'] = list(range(len(train_df)))
print("length of train_df:", len(train_df))

train_embeddings = inference(train_df, model, tokenizer, device)
print(len(train_embeddings))


misconception_mapping['query_text'] = misconception_mapping['MisconceptionName']
misconception_mapping['order_index'] = misconception_mapping['MisconceptionId']

doc_embeddings = inference(misconception_mapping, model, tokenizer, device)

print(len(doc_embeddings))

sentence_embeddings = np.concatenate([e.reshape(1, -1) for e in list(doc_embeddings.values())])
index_text_embeddings_index = {index: paper_id for index, paper_id in
                                         enumerate(list(doc_embeddings.keys()))}
sentence_embeddings_tensor = torch.tensor(sentence_embeddings).to(device)

predicts_test = []
predicts_test_25 = []
for _, row in tqdm(train_df.iterrows()):
    query_id = row['order_index']
    query_em = train_embeddings[query_id].reshape(1, -1)
    query_em = torch.tensor(query_em).to(device).view(1, -1)
    score = F.cosine_similarity(query_em, sentence_embeddings_tensor)
    sort_index = torch.sort(-score).indices.detach().cpu().numpy().tolist()[:200]
    pids = [index_text_embeddings_index[index] for index in sort_index]
    pids_25 = [index_text_embeddings_index[index] for index in sort_index[:25]]
    predicts_test.append(pids)
    predicts_test_25.append(pids_25)


train_df['new_had_recall_pids'] = predicts_test
train_df['preds'] = predicts_test_25

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def do(x, y):
    res = []
    for xi in x:
        if xi != y:
            res.append(xi)
    return res

train_df['new_had_recall_pids'] = list(
    map(lambda x, y: do(x, y), train_df['new_had_recall_pids'], train_df['answer_id']))

    
if EXTRA_DATA:
    train_df.to_csv(f"data/{model_path}_72b_choice_extra_q75_from_best_25_same_as_GPT_without_500_mining_res.csv", index=False)
else:

    from sklearn.model_selection import GroupKFold
    train_df = train_df.reset_index(drop=True)
    # Assuming 'QuestionId' is a column in train_df
    group_kfold = GroupKFold(n_splits=5)
    train_df['fold'] = -1  # Initialize a new column for fold indices
    
    # Assign fold numbers
    for fold_number, (train_idx, val_idx) in enumerate(group_kfold.split(train_df, groups=train_df['QuestionId'])):
        # print(val_idx)
        train_df.loc[val_idx, 'fold'] = fold_number
    train_df.to_csv(f"data/{model_path}_train_mining_res.csv", index=False)
    