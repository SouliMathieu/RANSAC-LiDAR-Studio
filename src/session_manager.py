"""État central du projet. Fonctions pures testables sans Streamlit."""
from pathlib import Path

def fresh():
    return dict(original=None,processed=None,loader=None,name=None,signature=None,size=0,pre=None,result=None,exports=None)

def active_points(state):
    return state['processed'] if state['processed'] is not None else state['original']

def commit_import(state,points,loader,name,signature,size):
    """Modifier le même objet en place : pas de référence périmée après import."""
    if not name or not loader.file_format or len(points)<3:
        raise ValueError('Import incomplet.')
    state.clear()
    state.update(fresh(),original=points,loader=loader,name=Path(name).name,signature=signature,size=size)

def invalidate(state):state.update(result=None,exports=None)

def commit_preprocessing(state,points,params):
    state.update(processed=points,pre=params);invalidate(state)
