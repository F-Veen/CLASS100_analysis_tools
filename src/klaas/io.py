'''Loading data and saving figures.'''

__all__ = [
    'list_tables',
    'load_sweep',
    'Sweep',
    'load_sweeps',
    'load_measurement_info',
    'load_selected_sweeps'
]

from pathlib import Path
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from matplotlib.style import available


def _connect_read_only(db_path):
    '''Open a read-only connection to the database'''
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f'Database not found: {path}')
    return sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)


def list_tables(db_path):
    '''Return the sorted names of all tables in the database.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite .db file.

    Returns
    -------
    list of str
        Table names, sorted alphabetically.
    '''
    with closing(_connect_read_only(db_path)) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return sorted(row[0] for row in rows)


_COLUMNS= {
    'c_': {'x': 'Ekin_set', 'y': 'counts'}
}


@dataclass
class Sweep:
    '''Sweep table: x, y and where it came from
     Parameters
    ----------
    name : str
        Table name in the database.
    x, y : np.ndarray
        Sweep data, sorted by ascending x. Units depend on the prefix (see _COLUMNS).
    extra : dict of str to np.ndarray
        The other columns of the table (e.g. 'vread', 'i_cap').
    db_path : Path or None
        File the sweep was loaded from.
    '''
    name: str
    x: np.ndarray
    y: np.ndarray
    extra: dict = field(default_factory=dict)
    db_path: Path | None = None

def _columns_for(table_name):
    '''Return (x_column,y_column) for a table based on its prefix'''
    for prefix, cols in _COLUMNS.items():
        if table_name.startswith(prefix):
            return cols['x'], cols['y']
    raise ValueError(f'Unkown sweep type for table {table_name!r}:'
                     f'expected a prefix in {list(_COLUMNS)}')



def load_sweep(db_path, table_name):
    '''Load one sweep table as a Sweep, sorted by x.

        Parameters
        ----------
        db_path : str or Path
            Path to the SQLite .db file.
        table_name : str
            Name of the table, starting with a known prefix ('c_' or 'v_').

        Returns
        -------
        Sweep
        '''
    x_column, y_column = _columns_for(table_name)

    with closing(_connect_read_only(db_path)) as conn:
        df = pd.read_sql(
            f'SELECT * FROM "{table_name}"', conn)
    for col in (x_column, y_column):
        if col not in df.columns:
            raise ValueError(f'Table {table_name!r} has no column {col!r}')

    df = df.sort_values(by=x_column, ascending=True).reset_index(drop=True)
    extra = {col: df[col].to_numpy() for col in df.columns if col not in (x_column, y_column)}
    return Sweep( name=table_name,x=df[x_column].to_numpy(),y=df[y_column].to_numpy(),extra=extra)

def load_sweeps(db_path, prefix='c_'):
    '''Load every table whose name starts with `prefix`.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite .db file.
    prefix : str
        Table prefix, e.g. 'c_' for CLASS100 sweeps.

    Returns
    -------
    dict of str to Sweep
        Keyed by table name. Ordered by measurement_nr if the database has a
        measurement_info table, otherwise alphabetically by table name.
    '''
    info = load_measurement_info(db_path)
    if info is not None:
        ordered = info.sort_values('measurement_nr')['table_name']
        names = [name for name in ordered if name.startswith(prefix)]
    else:
        names = [name for name in list_tables(db_path) if name.startswith(prefix)]
    if not names:
        raise ValueError(f'No tables starting with {prefix!r} in {db_path}; '
                         f'available: {list_tables(db_path)}')
    return load_selected_sweeps(db_path, names)


def load_measurement_info(db_path):
    '''Return the measurement_info as DataFrame or None if the table is missing.'''
    if 'measurement_info' not in list_tables(db_path):
        return None
    with closing(_connect_read_only(db_path)) as conn:
        return pd.read_sql('SELECT * FROM measurement_info', conn)


def load_selected_sweeps(db_path, table_names):
    '''Load the given tables as Sweeps.

       Parameters
       ----------
       db_path : str or Path
           Path to the SQLite .db file.
       table_names : iterable of str
           Table names, e.g. a filtered column of measurement_info.

       Returns
       -------
       dict of str to Sweep
           Keyed by table name, in the order given.
       '''
    table_names = list(table_names)
    available = list_tables(db_path)
    missing = [name for name in table_names if name not in available]
    if missing:
        raise ValueError(f'Tables nor found in {db_path}: {missing!r}')
    return {name: load_sweep(db_path,name) for name in table_names}
