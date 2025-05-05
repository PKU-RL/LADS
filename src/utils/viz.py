from itertools import chain
from typing import Dict, Optional

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE

import wandb

from src.env.utils import LORL_EVAL_INSTRS


def get_tokens(inputs, tokenizer):
    input_ids = inputs['input_ids']
    input_id_list = input_ids[0].tolist()  # Batch index 0
    tokens = tokenizer.convert_ids_to_tokens(input_id_list)[1:]
    return tokens


def plot_hist(stats, rot_x=True):
    plt.clf()
    plt.bar(stats.keys(), stats.values())
    plt.xticks(list(stats.keys()), list(stats.keys()), rotation='vertical' if rot_x else 'horizontal')
    return wandb.Image(plt)


def viz_matrix(words_dict, num_options, step, skip_words):
    words = sorted(set(chain(*words_dict.values())) - set(skip_words))

    def w_to_ind(word):
        return words.index(word)

    matrix = np.zeros([len(words), num_options])

    for o in range(num_options):
        for w in words_dict[o]:
            if w not in skip_words:
                matrix[w_to_ind(w), o] += 1

    # plot co-occurence matrix (words x options)
    plt.figure(figsize=(30, 10))
    sns.heatmap(matrix, yticklabels=words)
    # plt.plot()
    wandb.log({"Correlation Matrix": wandb.Image(plt)}, step=step)

    # Now if we normalize it by column (word freq for each option)
    plt.figure(figsize=(30, 10))
    matrix_norm_col = (matrix)/(matrix.sum(axis=0, keepdims=True) + 1e-6)
    sns.heatmap(matrix_norm_col, yticklabels=words)
    wandb.log({"Word Freq Matrix": wandb.Image(plt)}, step=step)

    # Now if we normalize it by row (option freq for each word)
    plt.figure(figsize=(30, 10))
    matrix_norm_row = (matrix)/(matrix.sum(axis=1, keepdims=True) + 1e-6)
    sns.heatmap(matrix_norm_row, yticklabels=words)
    wandb.log({"Option Freq Matrix": wandb.Image(plt)}, step=step)
    plt.close()


def viz_matrix_instr(instrs_dict, num_options, step):
    instrs = sorted(set(chain(*instrs_dict.values())))

    def instr_to_ind(instr):
        return instrs.index(instr)

    matrix = np.zeros([len(instrs), num_options])

    for o in range(num_options):
        for i in instrs_dict[o]:
            matrix[instr_to_ind(i), o] += 1

    # plot co-occurence matrix (words x options)
    plt.figure(figsize=(30, 10))
    sns.heatmap(matrix, yticklabels=instrs)
    # plt.plot()
    wandb.log({"Correlation Matrix": wandb.Image(plt)}, step=step)

    # Now if we normalize it by column (word freq for each option)
    plt.figure(figsize=(30, 10))
    matrix_norm_col = (matrix)/(matrix.sum(axis=0, keepdims=True) + 1e-6)
    sns.heatmap(matrix_norm_col, yticklabels=instrs)
    wandb.log({"Instr Freq Matrix": wandb.Image(plt)}, step=step)

    # Now if we normalize it by row (option freq for each word)
    plt.figure(figsize=(30, 10))
    matrix_norm_row = (matrix)/(matrix.sum(axis=1, keepdims=True) + 1e-6)
    sns.heatmap(matrix_norm_row, yticklabels=instrs)
    wandb.log({"Option Freq Matrix": wandb.Image(plt)}, step=step)
    plt.close()


TASKS = list(LORL_EVAL_INSTRS.keys())
TYPES = ["seen", "unseen verb", "unseen noun", "unseen verb noun", "human"]
COLORS = sns.color_palette()[:6]
MARKERS = ['o', 's', 'D', 'v', '^']


def viz_embed(embeds_dict: Dict[str, list], render_path: Optional[str] = None):
    instr_list, embed_list, task_list, type_list = [], [], [], []
    for instr, embeds in embeds_dict.items():
        instr_list.extend([instr] * len(embeds))
        embed_list.extend(embeds)

        for orig_instr, rephrasals in LORL_EVAL_INSTRS.items():
            if instr in sum(list(rephrasals.values()), []):
                task_id = TASKS.index(orig_instr)
                task_list.extend([task_id] * len(embeds))
                for rephrasal_type, rephrasal_instr_list in rephrasals.items():
                    if instr in rephrasal_instr_list:
                        type_id = TYPES.index(rephrasal_type)
                        type_list.extend([type_id] * len(embeds))
                        break
                break
    
    embed_list = np.array(embed_list)
    task_list = np.array(task_list)
    type_list = np.array(type_list)

    tsne = TSNE(n_components=2, random_state=0)
    tsne_embeds = tsne.fit_transform(embed_list)

    plt.figure(figsize=(10, 10))
    for task_id in range(len(TASKS)):
        for type_id in range(len(TYPES)):
            mask = (task_list == task_id) & (type_list == type_id)
            plt.scatter(tsne_embeds[mask, 0], tsne_embeds[mask, 1], color=COLORS[task_id], marker=MARKERS[type_id], label=f"{task_id}-{type_id}")
    plt.legend()
    plt.tight_layout()
    if render_path:
        plt.savefig(render_path)
    else:
        plt.savefig("tmp.png")
