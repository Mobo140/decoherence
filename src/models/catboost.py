"""Optional tabular predictor using exactly the supplied observation window."""
from __future__ import annotations

import dataclasses
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from src.domain import ports, value_objects
from src.models.physics_prior import remaining_to_risk
from src.training import loop, losses
from src.training.standardize import Standardizer
from src.training.targets import TargetTransform


@dataclasses.dataclass
class CatBoostPredictor(ports.IPredictor):
    """Time-major flattened windows; no latent context or extra measurements."""

    depth: int = 6
    t_max: float = 10.
    target_transform: str = 'identity'
    model: object = dataclasses.field(default=None,init=False,repr=False)
    target_scaler: Standardizer = dataclasses.field(default_factory=Standardizer,init=False)
    window_shape: tuple = dataclasses.field(default=(),init=False)

    @property
    def is_trained(self):return self.model is not None

    def train(self,dataset,**kwargs):
        from catboost import CatBoostRegressor
        options=loop.FitOptions.from_kwargs(kwargs)
        loss_spec=losses.get_loss(options.regression_loss)
        loss={'huber':'Huber:delta=1','mae':'MAE','mse':'RMSE'}.get(options.regression_loss)
        if loss is None and isinstance(loss_spec,losses.QuantileLossFunction):
            loss='Quantile:alpha='+str(loss_spec.quantile)
        if loss is None:raise ValueError('CatBoost supports huber, mae, mse and numeric quantile aliases.')
        train,val=dataset.train_idx,dataset.val_idx
        if not len(train) or not len(val):raise ValueError('Separate training and validation rows are required.')
        self.window_shape=tuple(dataset.sequences.shape[1:])
        transform=TargetTransform(self.target_transform)
        self.target_scaler=Standardizer.fit(transform.forward(dataset.remaining_time[train]))
        x_train=dataset.sequences[train].reshape(len(train),-1)
        x_val=dataset.sequences[val].reshape(len(val),-1)
        y_train=self.target_scaler.apply(transform.forward(dataset.remaining_time[train]))
        y_val=self.target_scaler.apply(transform.forward(dataset.remaining_time[val]))
        self.model=CatBoostRegressor(iterations=options.n_epochs,depth=self.depth,
            learning_rate=options.lr,loss_function=loss,random_seed=options.seed or 0,
            thread_count=1,allow_writing_files=False,verbose=False)
        self.model.fit(x_train,y_train,eval_set=(x_val,y_val),
                       early_stopping_rounds=100,use_best_model=True)
        history=self.model.get_evals_result()
        return loop.TrainResult(self,list(next(iter(history['learn'].values()))),
                               list(next(iter(history['validation'].values()))))

    def predict(self,window,t_obs,horizon):
        if not self.is_trained:raise RuntimeError('CatBoostPredictor is not trained.')
        window=np.asarray(window,dtype=np.float32)
        if window.shape!=self.window_shape:raise ValueError('Observation window shape differs from training.')
        norm=float(self.model.predict(window.reshape(1,-1))[0])
        remaining=float(TargetTransform(self.target_transform).inverse(
            norm*self.target_scaler.std+self.target_scaler.mean))
        time=float(np.clip(t_obs+remaining,max(0.,t_obs),max(0.,t_obs,self.t_max)))
        return value_objects.PredictionResult(time,remaining_to_risk(remaining,horizon),horizon)

    def state_bytes(self):
        if not self.is_trained:raise RuntimeError('CatBoostPredictor is not trained.')
        metadata=dict(depth=self.depth,t_max=self.t_max,target_transform=self.target_transform,
            window_shape=self.window_shape,target_mean=self.target_scaler.mean,target_std=self.target_scaler.std)
        output=io.BytesIO()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.cbm';self.model.save_model(str(path))
            with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
                z.writestr('catboost.json',json.dumps(metadata));z.writestr('model.cbm',path.read_bytes())
        return output.getvalue()

    @classmethod
    def from_bytes(cls,data):
        from catboost import CatBoostRegressor
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            m=json.loads(z.read('catboost.json'));model=cls(m['depth'],m['t_max'],m['target_transform'])
            model.window_shape=tuple(m['window_shape']);model.target_scaler=Standardizer(m['target_mean'],m['target_std'])
            model.model=CatBoostRegressor()
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'model.cbm';path.write_bytes(z.read('model.cbm'));model.model.load_model(str(path))
        return model
