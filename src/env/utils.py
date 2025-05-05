import random
import string
from typing import Any, Callable, Sequence

import cv2
import gym
import numpy as np
import yaml


def multimap(f: Callable, *xs: Any) -> Any:
    """
    Apply f at each leaf of the list of trees

    A tree is:
        * a (possibly nested) dict
        * a (possibly nested) DictType
        * any other object (a leaf value)

    `{"a": 1}`, `{"a": {"b": 2}}`, and `3` are all valid trees, where the leaf values
    are the integers

    :param f: function to call at each leaf, must take len(xs) arguments
    :param xs: a list of trees, all with the same structure

    :returns: A tree of the same structure, where each leaf contains f's return value.
    """
    first = xs[0]
    if isinstance(first, dict) or first.__class__.__name__ == "DictType":
        assert all(isinstance(x, dict) or first.__class__.__name__ == "DictType" for x in xs)
        assert all(sorted(x.keys()) == sorted(first.keys()) for x in xs)
        return {k: multimap(f, *(x[k] for x in xs)) for k in sorted(first.keys())}
    else:
        return f(*xs)
    

def getitem(x: Any, index: np.ndarray) -> Any:
    # x[index]
    return multimap(lambda x: x[index], x)


def concat(xs: Sequence[Any], axis: int = 0) -> Any:
    return multimap(lambda *xs: np.concatenate(xs, axis=axis), *xs)


def stack(xs: Sequence[Any], axis: int = 0) -> Any:
    return multimap(lambda *xs: np.stack(xs, axis=axis), *xs)


def to_list(x: Any) -> Any:
    if isinstance(x, dict):
        key_0 = list(x.keys())[0]
        length = len(x[key_0])
        assert all(len(v) == length for v in x.values())
        return split_element(x, 0, length)
    return list(x)


def split_element(x: Any, start: int, end: int) -> Sequence[Any]:
    result = []
    for i in range(start, end):
        element = multimap(lambda arr: arr[i], x)
        result.append(element)
    return result


def split(x: Any, sections: Sequence[int]) -> Sequence[Any]:
    result = []
    start = 0
    for end in sections:
        select_tree = multimap(lambda arr: arr[start:end], x)
        start = end
        result.append(select_tree)
    return result


def assign(x: dict, y: dict, index: np.ndarray) -> None:
    # x[index] = y
    def _func(a, b):
        a[index] = b
    multimap(_func, x, y)


def extend_dims(x: Any, axis: int = 0) -> Any:
    return multimap(lambda x: np.expand_dims(x, axis=axis), x)


def get_yaml_data(yaml_file):
    file = open(yaml_file, 'r', encoding="utf-8")
    file_data = file.read()
    file.close()
    
    data = yaml.load(file_data, Loader=yaml.FullLoader)
    return data


def split_episode(x, first):
    assert x.shape[0] == first.shape[0]
    assert x.shape[1] + 1 == first.shape[1]
    
    x_eps = []
    for xb, fb in zip(x, first):
        indices = np.where(fb)[0]
        for b, e in zip(indices[:-1], indices[1:]):
            x_eps.append(xb[b:e])
    
    return x_eps


def allsame(xs):
    """
    Returns whether all elements of sequence are the same
    """
    assert len(xs) > 0
    return all(x == xs[0] for x in xs[1:])


def _chunk_seq(x: Sequence, sizes: Sequence[int]) -> Sequence[Any]:
    result = []
    assert len(x) == sum(sizes), f"x has incorrect length {len(x)} != {sum(sizes)}"
    start = 0
    for size in sizes:
        end = start + size
        result.append(x[start:end])
        start = end
    return result


class String(gym.Space):
    def __init__(
        self,
        length=None,
        min_length=0,
        max_length=512,
    ):
        self.length = length
        self.min_length = min_length
        self.max_length = max_length
        self.letters = string.ascii_letters + " .,!-"
    
    def sample(self):
        length = random.randint(self.min_length, self.max_length)
        string = ""
        for i in range(length):
            letter = random.choice(self.letters)
            string += letter
        return string

    def contains(self, x):
        return type(x) == "str" and len(x) > self.min and len(x) < self.max
    
    def __eq__(self, __value: object) -> bool:
        return isinstance(__value, String) and (
            self.length == __value.length) and (
            self.min_length == __value.min_length) and (
            self.max_length == __value.max_length)


LORL_INSTRS_ABBR = {
    "close drawer": "CD",
    "open drawer": "OD",
    "turn faucet left": "FL",
    "turn faucet right": "FR",
    "move black mug right": "BR",
    "move white mug down": "WD",
}


LORL_INSTRS = [
    "close drawer",
    "open drawer",
    "turn faucet left",
    "turn faucet right",
    "move black mug right",
    "move white mug down",
    "open drawer and move black mug right",
    "move white mug right",
    "move black mug down",
    "close drawer and turn faucet right",
    "close drawer and turn faucet left",    
    "turn faucet left and move white mug down",
    "turn faucet right and close drawer",
    "move white mug down and turn faucet left",
    "pull the handle and move black mug down",
    "close the drawer, turn the faucet left and move black mug right",
    "open drawer and turn faucet counterclockwise",
    "slide the drawer closed and then shift white mug down",
]

LORL_COMPOSITION_INSTRS = ['open drawer and move black mug right',
                           'pull the handle and move black mug down',
                           'move white mug right',
                           'move black mug down',
                           'close drawer and turn faucet right',
                           'close drawer and turn faucet left',
                           'turn faucet left and move white mug down',
                           'turn faucet right and close drawer',
                           'move white mug down and turn faucet left',
                           'close the drawer, turn the faucet left and move black mug right',
                           'open drawer and turn faucet counterclockwise',
                           'slide the drawer closed and then shift white mug down']

LORL_EVAL_INSTRS = {
    # From the paper
    'close drawer': {'seen': ['close drawer'],
                     'unseen verb': ['shut drawer'],
                     'unseen noun': ['close container'],
                     'unseen verb noun': ['shut container'],
                     'human': ['push the drawer shut',
                               'push the drawer',
                               'shut the drawer',
                               'shut drawer',
                               'slide the drawer closed',
                               'shut the drawer',
                               'shut the dresser',
                               'shut the drawer.',
                               'shut the cupboard']},
    'open drawer': {'seen': ['open drawer'],
                    'unseen verb': ['pull drawer'],
                    'unseen noun': ['open container'],
                    'unseen verb noun': ['pull container'],
                    'human': ['pull the drawer open',
                              'pull the handle',
                              'pull the drawer handle',
                              'pull the drawer open',
                              'pull open the drawer',
                              'open the dresser',
                              'pull the drawer',
                              'unclose the cabinet']},
    'turn faucet left': {'seen': ['turn faucet left'],
                         'unseen verb': ['rotate faucet left'],
                         'unseen noun': ['turn tap left'],
                         'unseen verb noun': ['rotate tap left'],
                         'human': ['rotate the tap counterclockwise',
                                   'turn faucet away from camera',
                                   'rotate nozzle left',
                                   'faucet counterclockwise',
                                   'rotate the faucet left',
                                   'turn the faucet to the left',
                                   'rotate handle to the left',
                                   'turn faucet counterclockwise',
                                   'spin nozzle left']},
    'turn faucet right': {'seen': ['turn faucet right'],
                          'unseen verb': ['rotate faucet right'],
                          'unseen noun': ['turn tap right'],
                          'unseen verb noun': ['rotate tap right'],
                          'human': ['rotate tap clockwise',
                                    'turn faucet towards camera',
                                    'rotate nozzle right',
                                    'faucet clockwise',
                                    'rotate the faucet right',
                                    'turn the faucet to the right',
                                    'rotate handle rightward',
                                    'turn faucet clockwise',
                                    'twirl valve right']},
    'move black mug right': {'seen': ['move black mug right'],
                             'unseen verb': ['push black mug right'],
                             'unseen noun': ['move dark cup right'],
                             'unseen verb noun': ['push dark cup right'],
                             'human': ['translate the black cup to the right',
                                       'move black mug away from drawer',
                                       'push black cup right',
                                       'black mug right',
                                       'slide the black mug right',
                                       'move the dark mug to the right',
                                       'push black cup right',
                                       'move black mug right.',
                                       'shift dark cup right']},
    'move white mug down': {'seen': ['move white mug down'],
                            'unseen verb': ['push white mug down'],
                            'unseen noun': ['move light cup down'],
                            'unseen verb noun': ['push light cup down'],
                            'human': ['translate the white cup down',
                                      'move white mug closer to the faucet',
                                      'bring white cup down',
                                      'white mug down',
                                      'push the white mug down and left',
                                      'move the lighter mug down',
                                      'shift white mug down',
                                      'pull white mug to the front.',
                                      'reposition white glass down']},
}


def lorl_save_im(im, name):
    """
        Save an image
    """
    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    cv2.imwrite(name, im.astype(np.uint8))


def lorl_gt_reward(qpos, initial, instr):
    """
        Measure true task progress for different instructions
    """
    if instr == "open drawer":
        dist = initial[14] - qpos[14]
        s = dist > 0.02
    elif instr == "close drawer":
        dist = qpos[14] - initial[14]
        s = dist > 0.02
    elif instr == "turn faucet right":
        dist = initial[13] - qpos[13]
        s = dist > np.pi / 10
    elif instr == "turn faucet left":
        dist = qpos[13] - initial[13]
        s = dist > np.pi / 10
    elif instr == "move black mug right":
        dist = initial[11] - qpos[11]
        s = dist > 0.02
    elif instr == "move white mug down":
        dist = qpos[10] - initial[10]
        s = dist > 0.02
    # We added these -- not sure if they are correct. Can add more combinations as well.
    elif instr == "open drawer and move black mug right":
        dist1 = initial[14] - qpos[14]
        dist2 = initial[11] - qpos[11]
        s = dist1 > 0.02 and dist2 > 0.02
        dist = (dist1 + dist2)/2
    elif instr == "move white mug right":
        dist = initial[10] - qpos[10]
        s = dist > 0.02
    elif instr == "move black mug down":
        dist = qpos[11] - initial[11]
        s = dist > 0.02
    elif instr == "close drawer and turn faucet right":
        dist1 = qpos[14] - initial[14]
        dist2 = initial[13] - qpos[13]
        s = dist1 > 0.02 and dist2 > np.pi/10
        dist = (dist1 + dist2)/2
    elif instr == "close drawer and turn faucet left":
        dist1 = qpos[14] - initial[14]
        dist2 = qpos[13] - initial[13]
        s = dist1 > 0.02 and dist2 > np.pi/10
        dist = (dist1+dist2)/2
    elif instr == "turn faucet left and move white mug down":
        dist1 = qpos[13] - initial[13]
        dist2 = qpos[10] - initial[10]
        s = dist1 > np.pi/10 and dist2 > 0.02
        dist = (dist1 + dist2)/2
    elif instr == "turn faucet right and close drawer":
        dist1 = initial[13] - qpos[13]
        dist2 = qpos[14] - initial[14]
        s = dist1 > np.pi/10 and dist2 > 0.02
        dist = (dist1+dist2)/2
    elif instr == "move white mug down and turn faucet left":
        dist1 = qpos[13] - initial[13]
        dist2 = qpos[10] - initial[10]
        s = dist1 > np.pi/10 and dist2 > 0.02
        dist = (dist1 + dist2)/2
    elif instr == "pull the handle and move black mug down":
        dist1 = initial[14] - qpos[14]
        dist2 = qpos[11] - initial[11]
        s = dist1 > 0.02 and dist2 > 0.02
        dist = (dist1 + dist2)/2
    elif instr == "close the drawer, turn the faucet left and move black mug right":
        dist1 = qpos[14] - initial[14]
        dist2 = qpos[13] - initial[13]
        dist3 = initial[11] - qpos[11]
        s = dist1 > 0.02 and dist2 > np.pi/10 and dist3 > 0.02
        dist = (dist1 + dist2 + dist3)/3
    elif instr == "open drawer and turn faucet counterclockwise":
        dist1 = initial[14] - qpos[14]
        dist2 = qpos[13] - initial[13]
        s = dist1 > 0.02 and dist2 > np.pi / 10
        dist = (dist1 + dist2)/2
    elif instr == "slide the drawer closed and then shift white mug down":
        dist1 = qpos[14] - initial[14]
        dist2 = qpos[10] - initial[10]
        s = dist1 > 0.02 and dist2 > 0.02
        dist = (dist1 + dist2)/2
    else:
        dist = 0
        s = 0
    return dist, s


KITCHEN_TRAIN_TASKS = ['0123', '0134', '5012', '5013', '5014', '5023', '5034', '5124',
                       '5234', '5603', '5604', '5612', '5614', '5623', '5624', '5634',
                       '6012', '6013', '6014', '6023', '6024', '6234']

KITCHEN_TEST_TASKS = ['5602', '6034', '6123']

KITCHEN_ID2ELEMENT = ['bottom burner', 'top burner', 'light switch', 'slide cabinet', 'hinge cabinet', 'microwave', 'kettle']

KITCHEN_ID2INSTR = ["activate bottom burner", "activate top burner", "turn on light switch", "open sliding cabinet",
                    "open left hinge cabinet", "open microwave door", "move kettle to top left burner",]

KITCHEN_INSTR2ELEMENT = {}
for e, i in zip(KITCHEN_ID2ELEMENT, KITCHEN_ID2INSTR):
    KITCHEN_INSTR2ELEMENT[i] = e

KITCHEN_INSTR2ID = {}
for i, e in enumerate(KITCHEN_ID2INSTR):
    KITCHEN_INSTR2ID[e] = i

KITCHEN_TRAIN_INSTRS = []
for task in KITCHEN_TRAIN_TASKS:
    task_ids = [int(x) for x in task]
    instrs = [KITCHEN_ID2INSTR[i] for i in task_ids]
    KITCHEN_TRAIN_INSTRS.append(" and ".join(instrs))

KITCHEN_TEST_INSTRS = []
for task in KITCHEN_TEST_TASKS:
    task_ids = [int(x) for x in task]
    instrs = [KITCHEN_ID2INSTR[i] for i in task_ids]
    KITCHEN_TEST_INSTRS.append(" and ".join(instrs))


def kitchen_get_task_elements(instr: str):
    atomic_instrs = instr.split(" and ")
    
    task_elements = []
    for ai in atomic_instrs:
        task_elements.append(KITCHEN_INSTR2ELEMENT[ai])
    return task_elements


def kitchen_get_task_id(instr: str):
    atomic_instrs = instr.split(" and ")
    
    task_id = []
    for ai in atomic_instrs:
        task_id.append(KITCHEN_INSTR2ID[ai])
    return "".join([str(x) for x in task_id])
