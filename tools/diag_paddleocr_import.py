import sys
import os
import importlib.util
import traceback
import ctypes

def find_package_path(name):
    spec = importlib.util.find_spec(name)
    if spec and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]
    for p in sys.path:
        candidate = os.path.join(p, name)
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
        import paddleocr
        print('IMPORT_PADDLEOCR_OK', getattr(paddleocr, '__version__', 'NA'))
        return
    except Exception as e:
        print('IMPORT_ERROR', repr(e))
        traceback.print_exc()

    pkg_path = find_package_path('paddleocr')
    print('PADDLEOCR_PATH', pkg_path)
    if not pkg_path:
        print('paddleocr package folder not found on sys.path')
        return

    exts = ['.pyd', '.dll', '.so']
    bins = []
    for root, dirs, files in os.walk(pkg_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in exts:
                bins.append(os.path.join(root, f))

    if not bins:
        print('No binary files found under', pkg_path)
    else:
        print('Found binaries:', len(bins))
        for b in bins:
            try_load_lib(b)

    print('Done')

if __name__ == '__main__':
    main()
