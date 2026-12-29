import sqlite3

import pytest
from klaas import io


@pytest.fixture
def db_path(tmp_path):
    '''A small test database with two sweeps and measurement_info.'''
    path = tmp_path / 'test.db'
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE c_001 (Ekin_set REAL, counts REAL, Ekin_read REAL, Epass_read REAL)')
    conn.execute('CREATE TABLE c_002 (Ekin_set REAL, counts REAL, Ekin_read REAL, Epass_read REAL)')
    conn.executemany('INSERT INTO c_002 VALUES (?, ?, ?, ?)',
                     [(20.0, 100, 20.1, 10), (0.0, 1000, 0.1, 12), (10.0, 300, 10.1, 10)])
    conn.executemany('INSERT INTO c_001 VALUES (?, ?, ?, ?)',
                     [(21.0, 110, 20.1, 10), (1, 1100, 0.1, 12), (11.0, 400, 10.1, 10)])
    conn.execute('CREATE TABLE measurement_info '
                 '(measurement_nr INTEGER, table_name TEXT, n_measurements INTEGER, n_cycles INTEGER)')
    # measurement_nr deliberately differs from alphabetical order: c_002 was measured first
    conn.executemany('INSERT INTO measurement_info VALUES (?,?,?,?)',
                     [(2, 'c_001', 4, 2), (1, 'c_002', 5, 3)])
    conn.commit()
    conn.close()
    return path



def test_list_tables(db_path):
    assert io.list_tables(db_path) == ['c_001','c_002', 'measurement_info']


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.list_tables(tmp_path / 'does_not_exist.db')


def test_load_sweep_sorts_by_x(db_path):
    sweep = io.load_sweep(db_path, 'c_002')
    assert list(sweep.x) == [0.0, 10.0, 20.0]
    assert list(sweep.y) == pytest.approx([1000, 300, 100])
    assert set(sweep.extra) == {'Ekin_read', 'Epass_read'}


def test_load_sweep_unknown_prefix_raises(db_path):
    with pytest.raises(ValueError):
        io.load_sweep(db_path, 'measurement_info')

def test_load_sweeps_collects_all_with_prefix(db_path):
    sweeps = io.load_sweeps(db_path, 'c_')
    assert set(sweeps) == {'c_001', 'c_002'}
    assert sweeps['c_002'].name == 'c_002'


def test_load_sweeps_ordered_by_measurement_nr(db_path):
    assert list(io.load_sweeps(db_path, 'c_')) == ['c_002', 'c_001']


def test_load_sweeps_alphabetical_without_measurement_info(tmp_path):
    path = tmp_path / 'no_info.db'
    conn = sqlite3.connect(path)
    for name in ('c_002', 'c_001'):
        conn.execute(f'CREATE TABLE {name} (Ekin_set REAL, counts REAL)')
        conn.execute(f'INSERT INTO {name} VALUES (1.0, 10)')
    conn.commit()
    conn.close()
    assert list(io.load_sweeps(path, 'c_')) == ['c_001', 'c_002']


def test_load_measurement_info(db_path):
    info = io.load_measurement_info(db_path)
    assert len(info) == 2
    assert list(info['n_cycles']) == [2, 3]


def test_load_selected_sweeps_from_filter(db_path):
    info = io.load_measurement_info(db_path)
    names = info.loc[info['n_cycles'] == 3, 'table_name']
    sweeps = io.load_selected_sweeps(db_path, names)
    assert list(sweeps) == ['c_002']


def test_load_selected_sweeps_missing_raises(db_path):
    with pytest.raises(ValueError):
        io.load_selected_sweeps(db_path, ['c_001', 'c_999'])


def test_load_selected_sweeps_keeps_order(db_path):
    sweeps = io.load_selected_sweeps(db_path, ['c_002', 'c_001'])
    assert list(sweeps) == ['c_002', 'c_001']


def test_load_selected_sweeps_accepts_generator(db_path):
    names = (n for n in ['c_001', 'c_002'])
    assert len(io.load_selected_sweeps(db_path, names)) == 2


def test_load_sweeps_no_match_raises(db_path):
    with pytest.raises(ValueError):
        io.load_sweeps(db_path, 'x_')


def test_load_measurement_info_missing_returns_none(tmp_path):
    path = tmp_path / 'empty.db'
    sqlite3.connect(path).close()          # creates an empty database
    assert io.load_measurement_info(path) is None