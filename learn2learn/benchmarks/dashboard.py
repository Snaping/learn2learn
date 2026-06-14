#!/usr/bin/env python3

r"""
Training dashboard for real-time monitoring of meta-learning.

Provides a lightweight HTTP server that displays training metrics,
inner loop loss curves, and convergence progress in a web browser.
Uses only standard library (no external dependencies beyond matplotlib for charts).
"""

import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from collections import defaultdict


_DASHBOARD_HTML = '''<!DOCTYPE html>
<html>
<head>
    <title>Meta-Learning Training Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #f5f5f5; }
        .header { background: #2c3e50; color: white; padding: 16px 24px; }
        .header h1 { font-size: 20px; }
        .container { max-width: 1200px; margin: 0 auto; padding: 24px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
        .card { background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .card h3 { margin-bottom: 12px; color: #2c3e50; }
        .metric { font-size: 24px; font-weight: bold; color: #3498db; }
        .metric-label { font-size: 12px; color: #7f8c8d; text-transform: uppercase; }
        canvas { width: 100%; height: 200px; }
        .status { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }
        .status.active { background: #2ecc71; }
        .status.idle { background: #95a5a6; }
        #log { max-height: 200px; overflow-y: auto; font-family: monospace; font-size: 12px; padding: 8px; background: #f8f9fa; border-radius: 4px; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="header">
        <h1><span class="status" id="status-indicator"></span>Meta-Learning Training Dashboard</h1>
    </div>
    <div class="container">
        <div class="grid">
            <div class="card">
                <h3>Training Metrics</h3>
                <div class="metric-label">Current Epoch</div>
                <div class="metric" id="epoch">-</div>
                <div class="metric-label" style="margin-top:8px">Training Loss</div>
                <div class="metric" id="train-loss">-</div>
                <div class="metric-label" style="margin-top:8px">Validation Accuracy</div>
                <div class="metric" id="val-acc">-</div>
            </div>
            <div class="card">
                <h3>Performance</h3>
                <div class="metric-label">Elapsed Time</div>
                <div class="metric" id="elapsed">-</div>
                <div class="metric-label" style="margin-top:8px">Best Val Accuracy</div>
                <div class="metric" id="best-acc">-</div>
                <div class="metric-label" style="margin-top:8px">Epochs/Sec</div>
                <div class="metric" id="speed">-</div>
            </div>
        </div>
        <div class="card" style="margin-top:24px">
            <h3>Training Loss Curve</h3>
            <canvas id="loss-chart"></canvas>
        </div>
        <div class="card" style="margin-top:24px">
            <h3>Inner Loop Loss (Latest Task)</h3>
            <canvas id="inner-chart"></canvas>
        </div>
        <div class="card" style="margin-top:24px">
            <h3>Log</h3>
            <div id="log"></div>
        </div>
    </div>
    <script>
        const lossData = [];
        const innerData = [];
        let startTime = Date.now();

        function drawLine(canvas, data, color, yLabel) {
            const ctx = canvas.getContext('2d');
            const w = canvas.width = canvas.offsetWidth * 2;
            const h = canvas.height = canvas.offsetHeight * 2;
            ctx.clearRect(0, 0, w, h);
            if (data.length < 2) return;

            const pad = 60;
            const maxVal = Math.max(...data) * 1.1;
            const minVal = Math.min(...data) * 0.9;
            const range = maxVal - minVal || 1;

            ctx.strokeStyle = '#ddd';
            ctx.lineWidth = 1;
            for (let i = 0; i <= 4; i++) {
                const y = pad + (h - 2 * pad) * i / 4;
                ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
                ctx.fillStyle = '#999'; ctx.font = '20px sans-serif'; ctx.textAlign = 'right';
                ctx.fillText((maxVal - range * i / 4).toFixed(3), pad - 8, y + 6);
            }

            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.beginPath();
            data.forEach((v, i) => {
                const x = pad + (w - 2 * pad) * i / (data.length - 1);
                const y = pad + (h - 2 * pad) * (1 - (v - minVal) / range);
                i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
            });
            ctx.stroke();
        }

        async function update() {
            try {
                const res = await fetch('/api/metrics');
                const m = await res.json();
                document.getElementById('epoch').textContent = m.epoch || '-';
                document.getElementById('train-loss').textContent = m.train_loss ? m.train_loss.toFixed(4) : '-';
                document.getElementById('val-acc').textContent = m.val_accuracy ? (m.val_accuracy * 100).toFixed(1) + '%' : '-';
                document.getElementById('elapsed').textContent = ((Date.now() - startTime) / 1000).toFixed(0) + 's';
                document.getElementById('best-acc').textContent = m.best_accuracy ? (m.best_accuracy * 100).toFixed(1) + '%' : '-';
                document.getElementById('speed').textContent = m.epochs_per_sec ? m.epochs_per_sec.toFixed(2) : '-';
                document.getElementById('status-indicator').className = 'status ' + (m.status || 'idle');

                if (m.train_loss !== undefined) lossData.push(m.train_loss);
                drawLine(document.getElementById('loss-chart'), lossData, '#3498db');

                if (m.inner_loop_losses) {
                    innerData.length = 0;
                    m.inner_loop_losses.forEach(v => innerData.push(v));
                    drawLine(document.getElementById('inner-chart'), innerData, '#e74c3c');
                }

                if (m.log) {
                    const log = document.getElementById('log');
                    log.innerHTML = m.log;
                    log.scrollTop = log.scrollHeight;
                }
            } catch(e) {}
        }

        setInterval(update, 1000);
        update();
    </script>
</body>
</html>'''


class TrainingDashboard:
    """

    **Description**

    Lightweight training dashboard for real-time monitoring of meta-learning.

    Provides a simple HTTP server that displays:
    - Current training metrics (epoch, loss, accuracy)
    - Loss convergence curve
    - Inner loop loss changes (adaptation progress)
    - Training log

    **Arguments**

    * **port** (int, *optional*, default=8080) - HTTP server port.
    * **host** (str, *optional*, default='localhost') - HTTP server host.

    **Example**

    ~~~python
    dashboard = TrainingDashboard(port=8080)
    dashboard.start()  # Starts in background thread

    for epoch in range(num_epochs):
        loss, metrics = algorithm(task)
        dashboard.log_metrics(epoch, {
            'train_loss': loss.item(),
            'val_accuracy': val_acc,
            'inner_loop_losses': [0.5, 0.3, 0.2, 0.15, 0.1],
        })
    ~~~
    """

    def __init__(self, port=8080, host='localhost'):
        self.port = port
        self.host = host
        self._metrics = {
            'epoch': 0,
            'train_loss': None,
            'val_accuracy': None,
            'best_accuracy': 0.0,
            'inner_loop_losses': None,
            'status': 'idle',
            'log': '',
            'epochs_per_sec': 0.0,
        }
        self._lock = threading.Lock()
        self._start_time = time.time()
        self._server = None
        self._thread = None

    def start(self):
        """Start the dashboard HTTP server in a background thread."""
        dashboard = self

        class DashboardHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/' or self.path == '/index.html':
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.end_headers()
                    self.wfile.write(_DASHBOARD_HTML.encode())
                elif self.path == '/api/metrics':
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    with dashboard._lock:
                        self.wfile.write(json.dumps(dashboard._metrics).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass  # Suppress HTTP logs

        self._server = HTTPServer((self.host, self.port), DashboardHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the dashboard server."""
        if self._server:
            self._server.shutdown()
            self._server = None

    def log_metrics(self, epoch, metrics_dict):
        """

        **Description**

        Update the dashboard with new metrics.

        **Arguments**

        * **epoch** (int) - Current training epoch.
        * **metrics_dict** (dict) - Dictionary with keys like ``'train_loss'``,
            ``'val_accuracy'``, ``'inner_loop_losses'``.
        """
        with self._lock:
            self._metrics['epoch'] = epoch
            self._metrics['status'] = 'active'

            if 'train_loss' in metrics_dict:
                self._metrics['train_loss'] = metrics_dict['train_loss']

            if 'val_accuracy' in metrics_dict:
                self._metrics['val_accuracy'] = metrics_dict['val_accuracy']
                if metrics_dict['val_accuracy'] > self._metrics['best_accuracy']:
                    self._metrics['best_accuracy'] = metrics_dict['val_accuracy']

            if 'inner_loop_losses' in metrics_dict:
                self._metrics['inner_loop_losses'] = metrics_dict['inner_loop_losses']

            elapsed = time.time() - self._start_time
            if elapsed > 0:
                self._metrics['epochs_per_sec'] = epoch / elapsed

            # Append log entry
            log_line = (
                f'[Epoch {epoch}] '
                f'loss={metrics_dict.get("train_loss", "N/A")} '
                f'val_acc={metrics_dict.get("val_accuracy", "N/A")}'
            )
            self._metrics['log'] += log_line + '\n'
            # Keep only last 100 lines
            lines = self._metrics['log'].strip().split('\n')
            if len(lines) > 100:
                self._metrics['log'] = '\n'.join(lines[-100:]) + '\n'

    def log_inner_loop(self, step, losses):
        """

        **Description**

        Update the inner loop loss display.

        **Arguments**

        * **step** (int) - Current outer step/epoch.
        * **losses** (list) - List of inner loop loss values for one adaptation.
        """
        with self._lock:
            self._metrics['inner_loop_losses'] = losses

    @property
    def url(self):
        return f'http://{self.host}:{self.port}'

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
