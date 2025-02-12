from models import LSTM_VC, ScoreDeltaModel
import torch
import pickle
import pdb

if __name__=='__main__':
    d = pickle.load(open('1216645493_2022_06_09.pkl', 'rb'))
    a, b = LSTM_VC(18, 49, 1, 'cpu'), LSTM_VC(18, 49, 1, 'cpu')
    model = ScoreDeltaModel(a, b, 'cpu')

    lv = torch.tensor(d['last_v']).to('cpu')
    lti = torch.tensor(d['last_ti']).to('cpu')
    lty = torch.tensor(d['last_ty']).to('cpu')
    rv = torch.tensor(d['rest_v']).to('cpu')
    rti = torch.tensor(d['rest_ti']).to('cpu')
    rty = torch.tensor(d['rest_ty']).to('cpu')
    age = torch.tensor(d['age']).to('cpu').type_as(torch.FloatTensor())

    output = model(lv, lti, lty, rv, rti, rty, age, torch.zeros(1).to('cpu'))
    pdb.set_trace()
