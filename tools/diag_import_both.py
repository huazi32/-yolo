import sys
import traceback

def main():
    print('PY', sys.version)
    try:
        import paddle
        print('IMPORTED paddle', getattr(paddle, '__version__', 'NA'))
    except Exception as e:
        print('FAILED import paddle')
        traceback.print_exc()
    try:
        import paddleocr
        print('IMPORTED paddleocr', getattr(paddleocr, '__version__', 'NA'))
    except Exception as e:
        print('FAILED import paddleocr')
        traceback.print_exc()

if __name__ == '__main__':
    main()
