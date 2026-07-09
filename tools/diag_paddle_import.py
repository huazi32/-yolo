import sys
import os
import importlib.util
import traceback
import ctypes

def find_paddle_path():
    spec = importlib.util.find_spec('paddle')
    if spec and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]
    # fallback: search sys.path for a folder named 'paddle'
    for p in sys.path:
        candidate = os.path.join(p, 'paddle')
        if os.path.isdir(candidate):
            return candidate
    return None

def try_load_lib(path):
    try:
        ctypes.WinDLL(path)
        print('LOAD_OK', path)
    except Exception as e:
        print('LOAD_FAIL', path, '->', repr(e))

def main():
    print('PY', sys.version)
    try:
        import paddle
        print('IMPORT_PADDLE_OK', getattr(paddle, '__version__', 'NA'))
        return
    except Exception as e:
        print('IMPORT_ERROR', repr(e))
        traceback.print_exc()

    paddle_path = find_paddle_path()
    print('PADDLE_PATH', paddle_path)
    if not paddle_path:
        print('Paddle package folder not found on sys.path')
        return

    # list candidate binary files
    exts = ['.pyd', '.dll', '.lib']
    bins = []
    for root, dirs, files in os.walk(paddle_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in exts:
                bins.append(os.path.join(root, f))

    if not bins:
        print('No .pyd/.dll files found under', paddle_path)
        return

    print('Found binaries:', len(bins))
    for b in bins:
        try_load_lib(b)

    print('Done')

if __name__ == '__main__':
    main()
