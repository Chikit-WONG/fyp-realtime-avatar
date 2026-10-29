import math
DEFAULT={'method':'off','gain':0.05,'mix':0.75}
def validate_identity(value):
    if not isinstance(value,dict) or set(value)-set(DEFAULT):raise ValueError('Invalid identity settings fields')
    result={**DEFAULT,**value}
    if result['method'] not in {'off','concat','idanim'}:raise ValueError('Unknown identity method')
    for key,maximum in [('gain',0.5),('mix',1.0)]:
        if isinstance(result[key],bool):raise ValueError('Invalid '+key)
        try:number=float(result[key])
        except (ValueError,TypeError):raise ValueError('Invalid '+key)
        if not math.isfinite(number) or not 0<=number<=maximum:raise ValueError(f'{key} must be between 0 and {maximum}')
        result[key]=number
    return result
