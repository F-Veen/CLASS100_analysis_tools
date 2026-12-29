import sqlite3

import pytest
from klaas import io


@pytest.fixture
def db_path(tmp_path):
    '''A small test database with two sweeps and measurement_info.'''
    path = tmp_path / 'test.db'
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE v_002 (vret REAL, i_fc REAL, vread REAL, i_cap REAL)')
    conn.executemany('INSERT INTO v_002 VALUES (?, ?, ?, ?)',
                     [(20.0, 1e-9, 20.1, 2e-9), (0.0, 3e-9, 0.1, 4e-9), (10.0, 2e-9, 10.1, 3e-9)])
    conn.execute('CREATE TABLE c_001 (Ekin_set REAL, counts REAL, Ekin_read REAL, Epass_read REAL)')
    conn.execute('CREATE TABLE measurement_info (n_measurements INTEGER, n_cycles INTEGER)')
    conn.execute('INSERT INTO measurement_info VALUES (5, 3)')
    conn.commit()
    conn.close()
    return path


def test_list_tables(db_path):
    assert io.list_tables(db_path) == ['c_001', 'measurement_info', 'v_002']


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.list_tables(tmp_path / 'does_not_exist.db')