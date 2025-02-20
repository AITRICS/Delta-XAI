from models import LSTM_VC, ScoreDeltaModel
from explainer.explainers import ShapleyValueSamplingExplainer
import torch
import pickle
import pdb

if __name__=='__main__':
    base = pickle.load(open('base.pkl', 'rb'))
    d = pickle.load(open('test.pkl', 'rb'))
    a, b = LSTM_VC(18, 49, 1, 'cpu').eval(), LSTM_VC(18, 49, 1, 'cpu').eval()
    checkpoint = torch.load('MAES/model.dtr.0.pth.tar')
    a.load_state_dict(checkpoint['model_state'])
    b.load_state_dict(checkpoint['model_state'])
    model = ScoreDeltaModel(a, b, 'cpu').eval()

    lv = torch.tensor(d['last_v']).to('cpu')[-10:]
    lti = torch.tensor(d['last_ti']).to('cpu')[-10:]
    lty = torch.tensor(d['last_ty']).to('cpu')[-10:]
    rv = torch.tensor(d['rest_v']).to('cpu')[-10:]
    rti = torch.tensor(d['rest_ti']).to('cpu')[-10:]
    rty = torch.tensor(d['rest_ty']).to('cpu')[-10:]
    age = torch.tensor(d['age']).to('cpu').type_as(torch.FloatTensor())[-10:]

    #lv0 = torch.ones(lv.shape).to('cpu')[-10:]*-1
    lv0 = torch.tensor(base['data']).to('cpu').repeat(10, 1)
    age0 = torch.tensor(base['age']).to('cpu').repeat(10).type_as(torch.FloatTensor())

    output, scoreA, scoreB = model(lv, lti, lty, rv, rti, rty, age, torch.zeros(1).to('cpu'))
    output0, scoreA, scoreB0 = model(lv0, lti, lty, rv, rti, rty, age0, torch.zeros(1).to('cpu'))

    explainer = ShapleyValueSamplingExplainer('cpu', base, 10)
    explainer.set_model(model)
    shap = explainer.attribute(lv, lti, lty, rv, rti, rty, age.view(-1, 1))
