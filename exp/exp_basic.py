import os
import torch
from models import Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
    Informer, LightTS, Reformer, ETSformer, Pyraformer, PatchTST, MICN, Crossformer, FiLM, iTransformer, \
    Koopa, TiDE, FreTS, TimeMixer, TSMixer, SegRNN, MambaSimple, TemporalFusionTransformer, SCINet, PAttn, TimeXer, \
    WPMixer, MultiPatchFormer, iCross, VCformer, MultiTransformerplus, CycleNet, STGCN, STPGNN, TimeFilter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'ETSformer': ETSformer,
            'PatchTST': PatchTST,
            'Pyraformer': Pyraformer,
            'MICN': MICN,
            'Crossformer': Crossformer,
            'FiLM': FiLM,
            'iTransformer': iTransformer,
            'Koopa': Koopa,
            'TiDE': TiDE,
            'FreTS': FreTS,
            'MambaSimple': MambaSimple,
            'TimeMixer': TimeMixer,
            'TSMixer': TSMixer,
            'SegRNN': SegRNN,
            'TemporalFusionTransformer': TemporalFusionTransformer,
            "SCINet": SCINet,
            'PAttn': PAttn,
            'TimeXer': TimeXer,
            'WPMixer': WPMixer,
            'MultiPatchFormer': MultiPatchFormer,
            'iCross': iCross,
            'VCformer': VCformer,
            "MultiTransformerplus": MultiTransformerplus,
            "CycleNet": CycleNet,
            "STGCN": STGCN,
            "STPGNN": STPGNN,
            "TimeFilter": TimeFilter,
        }
        self.model_dict_ml = {
            'SVR': MultiOutputRegressor(SVR(
                kernel='rbf', degree=3, gamma='auto',
                coef0=0.0, tol=0.001, C=1, epsilon=0.01,
                shrinking=True, cache_size=100,
                verbose=False, max_iter=-1
            )),
            'RF': RandomForestRegressor(
                random_state=self.args.random_state,
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1
            ),
            'BR': MultiOutputRegressor(BayesianRidge()),
            'LR': LinearRegression()
        }
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict['Mamba'] = Mamba

        self.device = self._acquire_device()
        if self.args.task_name == 'ml':
            self.model = self._build_model()
        else:
            self.model = self._build_model().to(self.device)
            # Print model parameter summary once after construction
            try:
                from utils.param_counter import print_model_parameters
                print_model_parameters(self.model, self.args.model)
            except Exception as e:
                # Non-fatal: continue even if counting fails
                print(f"[Warn] Failed to print model parameter summary: {e}")

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.task_name != 'ml':
            if self.args.use_gpu and self.args.gpu_type == 'cuda':
                os.environ["CUDA_VISIBLE_DEVICES"] = str(
                    self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
                device = torch.device('cuda:{}'.format(self.args.gpu))
                print('Use GPU: cuda:{}'.format(self.args.gpu))
            elif self.args.use_gpu and self.args.gpu_type == 'mps':
                device = torch.device('mps')
                print('Use GPU: mps')
            else:
                device = torch.device('cpu')
                print('Use CPU')
            return device
        else:
            # For machine learning models, we use CPU by default
            device = torch.device('cpu')
            print('Using CPU for machine learning models')
            return device
    # def _get_data(self, flag):
    #     pass
    #
    # def vali(self):
    #     pass
    #
    # def train(self):
    #     pass
    #
    # def test(self):
    #     pass
