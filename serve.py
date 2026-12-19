"""Local-only demo server; browser tests POST measured results here."""
import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=8765)
parser.add_argument('--report', default='results-local.json')
args = parser.parse_args()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def do_POST(self):
        if self.path not in ('/progress', '/result'):
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/result':
            (ROOT / args.report).write_text(json.dumps(data, indent=2) + '\n')
            print('REPORT', json.dumps({'ok': data.get('ok'), 'error': data.get('error'), 'cases': len(data.get('cases', []))}), flush=True)
        else:
            print('CASE', json.dumps({k:data.get(k) for k in ['name','finalLoss','referenceMaxError','blockMaxSpread','passed','renderMs']}), flush=True)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'ok')

    def log_message(self, fmt, *values):
        if self.path not in ('/progress', '/result'):
            super().log_message(fmt, *values)

print(f'Open http://127.0.0.1:{args.port}/ (test.html runs verification)', flush=True)
ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
