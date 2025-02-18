from models import LSTM_VC, ScoreDeltaModel
from explainer.explainers import ShapleyValueSamplingExplainer
import torch
import pickle
import pdb

if __name__=='__main__':
    base = pickle.load(open('base.pkl', 'rb'))
    d = pickle.load(open('test.pkl', 'rb'))
    a, b = LSTM_VC(18, 49, 1, 'cpu'), LSTM_VC(18, 49, 1, 'cpu')
    checkpoint = torch.load('MAES/model.dtr.0.pth.tar')
    a.load_state_dict(checkpoint['model_state'])
    b.load_state_dict(checkpoint['model_state'])
    model = ScoreDeltaModel(a, b, 'cpu')

    lv = torch.tensor(d['last_v']).to('cpu')
    lti = torch.tensor(d['last_ti']).to('cpu')
    lty = torch.tensor(d['last_ty']).to('cpu')
    rv = torch.tensor(d['rest_v']).to('cpu')
    rti = torch.tensor(d['rest_ti']).to('cpu')
    rty = torch.tensor(d['rest_ty']).to('cpu')
    age = torch.tensor(d['age']).to('cpu').type_as(torch.FloatTensor())

    output = model(lv, lti, lty, rv, rti, rty, age, torch.zeros(1).to('cpu'))

    explainer = ShapleyValueSamplingExplainer('cpu', base, 10)
    explainer.set_model(model)
    shap = explainer.attribute(lv, lti, lty, rv, rti, rty, age.view(-1, 1))
    pdb.set_trace()
