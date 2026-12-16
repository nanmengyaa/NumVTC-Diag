"""Enable projector gradients on the local model instance."""
import inspect
import textwrap
from types import MethodType

def unlock(model):
    inner=model.model
    original=inner.forward.__func__
    source=textwrap.dedent(inspect.getsource(original))
    needle='with torch.no_grad():'
    if source.count(needle)!=1 or 'masked_scatter_' not in source:
        raise RuntimeError('Vision forward layout differs from the inspected revision')
    patched=source.replace(needle,'with torch.set_grad_enabled(self.training and torch.is_grad_enabled()):')
    names={}
    exec(compile(patched,'<probe-b-full projector forward>','exec'),original.__globals__,names)
    inner.forward=MethodType(names['forward'],inner)
    inner.projector.requires_grad_(True)
    for param in inner.projector.parameters():
        param.data=param.data.float()
    return original
