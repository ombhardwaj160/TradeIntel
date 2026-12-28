"""Compare a frozen selection and its baseline on identical labelled rows."""
import numpy as np


def assess(frame, selection):
    keep=np.asarray(selection,dtype=bool)
    if keep.shape!=(len(frame),):
        raise ValueError('Selection must align to the supplied forecast rows')
    chosen=frame.loc[keep]
    if chosen[['session','actual','pred','control']].isna().any().any():
        raise ValueError('Matched rows require both decisions and a verified label')
    daily=chosen.assign(model_correct=chosen.pred.eq(chosen.actual),
                        control_correct=chosen.control.eq(chosen.actual)).groupby('session')[
                            ['model_correct','control_correct']].mean()
    return dict(rows=len(chosen),dates=len(daily),coverage=len(chosen)/len(frame) if len(frame) else None,
                accuracy=float(daily.model_correct.mean()) if len(daily) else None,
                matched_control_accuracy=float(daily.control_correct.mean()) if len(daily) else None,
                paired_gain=float((daily.model_correct-daily.control_correct).mean()) if len(daily) else None)
