"""Bounded-memory import/export for legacy I/Q CSV and recorded NPY files."""
import csv
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
import uuid

import numpy as np


def export_segments(input_path, output_dir, length=2560, normalize=True, progress=lambda *_: None):
    if type(length) is not int or length <= 0:
        raise ValueError("分段长度必须为正整数")
    source = np.load(input_path, mmap_mode="r", allow_pickle=False)
    try:
        if source.ndim != 1 or not np.iscomplexobj(source):
            raise ValueError("输入必须为一维复数NPY")
        if len(source) < length:
            raise ValueError("数据不足一个完整分段")
        output = _new_output(output_dir)
        count = len(source)//length
        for index in range(count):
            data = np.array(source[index*length:(index+1)*length], dtype=np.complex128)
            _save_chunk(data, output/f"sig_{index:06d}.npy", normalize)
            if index % 100 == 0 or index == count-1:
                progress(index+1, count)
        return {"output": str(output), "files": count, "remainder": len(source)%length}
    finally:
        source._mmap.close()


def _new_output(parent):
    path = Path(parent)/("segments_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6])
    path.mkdir(parents=True, exist_ok=False)
    return path


def _save_chunk(data, path, normalize):
    if not np.isfinite(data).all():
        raise ValueError("输入包含非有限值")
    if normalize:
        power = np.mean(abs(data)**2)
        if not np.isfinite(power) or power <= 0:
            raise ValueError("分段平均功率无效")
        data = data/np.sqrt(power)
    np.save(path, data, allow_pickle=False)


def convert_csv_pair(i_file, q_file, output_dir, length=2560, normalize=True, progress=lambda *_:None):
    if type(length) is not int or length <= 0:
        raise ValueError("分段长度必须为正整数")
    if Path(i_file).resolve() == Path(q_file).resolve():
        raise ValueError("I与Q应选择两个不同的文件")
    output = _new_output(output_dir)
    chunk = np.empty(length, dtype=np.complex128)
    fill = files = samples = 0
    with open(i_file, newline="", encoding="utf-8-sig") as fi, open(q_file, newline="", encoding="utf-8-sig") as fq:
        for line, (row_i, row_q) in enumerate(zip_longest(csv.reader(fi), csv.reader(fq)), 1):
            if row_i is None or row_q is None:
                raise ValueError(f"I/Q行数不一致，错误位于第{line}行")
            fields_i, fields_q = ([v.strip() for v in r if v.strip()] for r in (row_i, row_q))
            if not fields_i and not fields_q:
                continue
            if not fields_i or not fields_q:
                raise ValueError(f"第{line}行I/Q一侧为空，禁止跳过以免错位")
            try:
                value = complex(float(fields_i[-1]), float(fields_q[-1]))
            except ValueError as exc:
                raise ValueError(f"第{line}行最后一列必须为数值；请先移除表头") from exc
            if not np.isfinite(value):
                raise ValueError(f"第{line}行包含非有限值")
            chunk[fill] = value
            fill += 1
            samples += 1
            if fill == length:
                _save_chunk(chunk.copy(), output/f"sig_{files:06d}.npy", normalize)
                files += 1
                fill = 0
                if files % 100 == 0:
                    progress(files, 0)
    if not files:
        raise ValueError("数据不足一个完整分段")
    progress(files, files)
    return {"output": str(output), "files": files, "remainder": fill, "input_samples": samples}

def export_iq(source_path, directory, kind, bits=None, decimals=None, block_size=65536):
    """Export a complete complex recording, without normalizing or dropping the tail."""
    if kind not in ('npy','csv') or bits not in (None,32,64):
        raise ValueError('导出格式或精度无效')
    if decimals is not None and (type(decimals) is not int or not 0<=decimals<=17):
        raise ValueError('小数位数须在 0 到 17 之间')
    if not str(directory).strip() or not str(source_path).strip():
        raise ValueError('请选择源文件和导出目录')
    source_path=Path(source_path)
    if source_path.suffix.lower()!='.npy' or not source_path.is_file():
        raise ValueError('请选择有效的复数 NPY 文件')
    source=np.load(source_path,mmap_mode='r',allow_pickle=False)
    try:
        if source.ndim!=1 or not len(source) or source.dtype.type not in (np.complex64,np.complex128):
            raise ValueError('请选择一维复数 IQ 数据')
        bits=bits or source.real.dtype.itemsize*8
        dtype=np.complex64 if bits==32 else np.complex128
        directory=Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        # Exclusive creation protects both recordings and previous exports.
        for i in range(10000):
            suffix='' if i==0 else f'_{i}'
            target=directory/f'{source_path.stem}{suffix}.{kind}'
            try:
                stream=target.open('xb')
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError('同名文件过多，请更换目录')
        try:
            with stream, np.errstate(over='raise',invalid='raise'):
                if kind=='npy':
                    np.lib.format.write_array_header_1_0(stream,dict(
                        descr=np.dtype(dtype).str,fortran_order=False,shape=source.shape))
                else:
                    stream.write(b'I,Q\n')
                    fmt=f'%.{decimals}f' if decimals is not None else ('%.9g' if bits==32 else '%.17g')
                for offset in range(0,len(source),block_size):
                    chunk=source[offset:offset+block_size]
                    if not np.isfinite(chunk).all():
                        raise ValueError('源文件包含非有限数值')
                    if decimals is not None and kind=='npy':
                        chunk=np.round(chunk.astype(np.complex128,copy=False),decimals)
                    chunk=chunk.astype(dtype,copy=False)
                    if kind=='npy':
                        stream.write(chunk.tobytes())
                    else:
                        np.savetxt(stream,np.column_stack((chunk.real,chunk.imag)),fmt=fmt,delimiter=',')
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return dict(output=str(target),samples=len(source))
    finally:
        source._mmap.close()
