import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from torch.autograd import Variable


class EnsembleModel(nn.Module):
    def __init__(self, model_list):
        """
        앙상블에 사용할 모델 리스트를 초기화
        """
        super().__init__()
        
        # model_list -> nn.ModuleList
        # (원래 코드) self.model_list = model_list
        self.model_list = nn.ModuleList(model_list)

    def forward(self, *args, return_std=False):
        """
        * 입력 데이터를 각 모델에 전달하여 앙상블 출력을 생성
        """
        temp_list = []                  # 각 모델의 출력을 저장할 리스트
        for model in self.model_list:   # 10번 반복(각 모델에 대해)
            temp = model(*args)         # 입력 데이터를 모델에 전달하여 출력을 얻음
            if len(temp.shape) > 1:   
                temp = temp.squeeze(1)  # 출력의 불필요한 차원 제거
            temp_list.append(temp)

        output = torch.mean(torch.stack(temp_list, 1), 1)   # 각 모델의 출력을 텐서로 쌓은 뒤 평균값 계산
        if return_std:
            std = torch.std(torch.stack(temp_list, 1), 1)   # 표준편차를 계산
            return output, std

        return output


class LSTM(nn.Module):
    def __init__(self, num_inputs=18, num_classes=1):
        super(LSTM, self).__init__()

        self.lstm = nn.LSTM(num_inputs, 10, 1, batch_first=True,
                            bidirectional=True)

        self.input_att = nn.Linear(num_inputs, num_inputs)

        self.static = nn.Sequential(
                nn.Linear(num_inputs+1, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
                nn.ReLU(),
                nn.BatchNorm1d(16))

        self.dynamic_reg = nn.Linear(10*2, num_inputs)
        self.dynamic_att = nn.Linear(10*2, 1)

        self.final_fc1 = nn.Linear(10*2+16, 64)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(64)
        self.final_fc2 = nn.Linear(64, num_classes)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.5)
        self.softmax = nn.Softmax(-1)
        self.softmax2 = nn.Softmax(-1)

    def forward(self, x, age):
        """
        Parameters:
        - x: 시계열 입력 데이터 (batch_size x sequence_length x num_inputs)
        - age: 정적 특징 데이터
        """

        last_obs = x[:, -1] # 마지막 시점 데이터 추출
        static = torch.cat([age.unsqueeze(-1), last_obs], -1)   # 정적 데이터를 age와 last_obs로 결합
        static_output = self.static(static)


        input_att = self.softmax(self.input_att(x))     # 입력 데이터의 각 특징에 대한 attentions 가중치 계산
        x = input_att * x                               # 계산된 가중치를 원본 입력에 적용
        dynamic, _ = self.lstm(x)                       # LSTM 통과
        reg = self.dynamic_reg(dynamic)                 # 동적 특징에 대한 회귀 분석 수행
        dynamic_att = self.softmax2(self.dynamic_att(dynamic).squeeze())    # 동적 특징 attention
        dynamic_output = torch.mean(dynamic * dynamic_att.unsqueeze(-1), 1) # 가중 평균 계산

        final_input = torch.cat([static_output, dynamic_output], -1)    # 정적/동적 특징 결합
        
        output = self.final_fc1(final_input)
        output = self.relu(output)
        output = self.bn(output)
        output = self.dropout(output)
        output = self.final_fc2(output)
       
        return self.sigmoid(output)
