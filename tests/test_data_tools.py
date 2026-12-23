from pathlib import Path
import numpy as np
import pytest
from usrp_studio.data_tools import convert_csv_pair,export_segments


def test_legacy_pair_matches_normalized_complex_samples(tmp_path):
    original=Path(__file__).resolve().parents[2]/'04-Signal_Processing'/'01-data'/'save_test'
    fi=next(original.glob('*_real.csv'));fq=next(original.glob('*_imag.csv'))
    result=convert_csv_pair(fi,fq,tmp_path)
    assert result['files']==2 and result['remainder']==80
    source=np.loadtxt(fi)+1j*np.loadtxt(fq)
    for index in (0,1):
        data=source[index*2560:(index+1)*2560]
        np.testing.assert_allclose(np.load(Path(result['output'])/f'sig_{index:06d}.npy'),data/np.sqrt(np.mean(abs(data)**2)))


def test_csv_misalignment_is_an_error(tmp_path):
    fi,fq=tmp_path/'i.csv',tmp_path/'q.csv'
    fi.write_text('1\n\n3\n');fq.write_text('1\n2\n3\n')
    with pytest.raises(ValueError,match='一侧为空'):
        convert_csv_pair(fi,fq,tmp_path,2)


def test_npy_export_never_overwrites_and_preserves_amplitude_option(tmp_path):
    source=np.arange(100)+1j*np.ones(100)
    np.save(tmp_path/'source.npy',source)
    a=export_segments(tmp_path/'source.npy',tmp_path,32,False)
    b=export_segments(tmp_path/'source.npy',tmp_path,32,False)
    assert a['output']!=b['output'] and a['remainder']==4
    np.testing.assert_array_equal(np.load(Path(a['output'])/'sig_000000.npy'),source[:32])
