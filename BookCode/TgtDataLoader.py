import torch
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

np.random.seed(0)
sample_list = []
count = 0
while count < 64:
    temInt = np.random.randint(0, 1700)
    if temInt not in sample_list:
        sample_list.append(int(temInt))
        count += 1
sample_list.sort()
print(sample_list)


def make_dataset(data_duration=3, label_duration=1):
    flow_data_list = []
    x_data_list = []
    y_data_list = []
    for mon in range(1, 13):
        if mon < 10:
            date_str = str(2015) + '0' + str(mon)
        else:
            date_str = str(2015) + str(mon)
        flow_data_list.append(np.fromfile('./Data/CitiBike' + '/bike_%s' % date_str))

    raw_flow_data = np.concatenate(flow_data_list, axis=0).reshape((-1, 32, 32, 2))
    # raw = raw_flow_data
    raw = (raw_flow_data - raw_flow_data.min()) / (raw_flow_data.max() - raw_flow_data.min())

    for i in range(data_duration, len(raw)):
        x_data = raw[i-data_duration:i]
        # print(x_data.shape)
        x_data = x_data.reshape(1, -1, raw.shape[1], raw.shape[2], 2)
        # print(x_data.shape)
        x_data_list.append(x_data)

        y_data = raw[i:i+label_duration]
        y_data = y_data.reshape(1, -1, raw.shape[1], raw.shape[2], 2)
        # print(y_data.shape)
        y_data_list.append(y_data)
    x_data_list = np.concatenate(x_data_list, axis=0)
    y_data_list = np.concatenate(y_data_list, axis=0)
    return x_data_list, y_data_list


class CitiBikeDataset(Dataset):
    def __init__(self, mode=None, split=None):
        people_data_x, people_data_y = make_dataset()
        # people_data_x = people_data_x.transpose(0, 1, 4, 2, 3)
        people_data_x = people_data_x.transpose(0, 4, 1, 2, 3)
        # people_data_y = people_data_y.transpose(0, 1, 4, 2, 3)
        people_data_y = people_data_y.transpose(0, 4, 1, 2, 3)
        self.mode = mode
        self.split = split

        if self.split is None:
            self.split = [121*24, 31*24, 30*24]
        
        if self.mode == 'train':
            # self.x_data = people_data_x[0:self.split[0]]
            # self.y_data = people_data_y[0:self.split[0]]
            self.x_data = []
            self.y_data = []
            for i in sample_list:
                self.x_data.append(people_data_x[0:self.split[0]][i:i+1])
                self.y_data.append(people_data_y[0:self.split[0]][i:i+1])
            self.x_data = np.concatenate(self.x_data, 0)
            self.y_data = np.concatenate(self.y_data, 0)
        elif self.mode == 'validate':
            self.x_data = people_data_x[self.split[0]:self.split[0]+self.split[1]]
            self.y_data = people_data_y[self.split[0]:self.split[0]+self.split[1]]
        elif self.mode == 'test':
            self.x_data = people_data_x[self.split[0]+self.split[1]:]
            self.y_data = people_data_y[self.split[0]+self.split[1]:]
    
    def __len__(self):
        return len(self.x_data)
    
    def __getitem__(self, item):
        self.sample_x = self.x_data[item]
        self.sample_y = self.y_data[item]
        return self.sample_x, self.sample_y
