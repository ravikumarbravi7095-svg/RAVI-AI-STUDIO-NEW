from http.server import BaseHTTPRequestHandler, HTTPServer
import json

class RAVIHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json({"status": "ok"})

    def do_GET(self):
        if self.path == "/health":
            self.send_json({
                "project": "RAVI AI STUDIO",
                "status": "healthy",
                "video_generation": "not_configured"
            })
        else:
            self.send_json({"error": "Not Found"}, 404)

    def do_POST(self):
        self.send_json({
            "error": "AI video model is not connected yet",
            "status": "not_configured"
        }, 501)

print("RAVI AI BACKEND")
