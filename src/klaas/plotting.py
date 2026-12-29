'''Plotting helpers.'''

__all__ = [
    'style_path'
]

from pathlib import Path

_STYLE_DIR =  Path(__file__).parent / 'plot_styles'

def style_path(name='Dark_theme'):
    '''Return the path to one of the klaas matplotlib styles.'''
    path = _STYLE_DIR / f'{name}.mplstyle'
    if not path.exists():
        raise ValueError(f'Unknown style {name!r}; available: '
                         f'{[p.stem for p in _STYLE_DIR.glob("*.mplstyle")]}')
    return path