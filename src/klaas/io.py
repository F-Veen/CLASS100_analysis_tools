'''Loading data and saving figures.'''

__all__ = [
    'list_tables',
]

from pathlib import Path
import sqlite3
from contextlib import closing

import pandas as pd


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