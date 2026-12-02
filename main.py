from http.server import BaseHTTPRequestHandler, HTTPServer
import json

class RAVIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ["/", "/health"]:
            data = {
                "project": "RAVI AI STUDIO",
                "status": "healthy",
                "backend": "RAVI AI"
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        else:
            self.send_error(404, "Not Found")

server = HTTPServer(("127.0.0.1", 8000), RAVIHandler)
print("RAVI AI BACKEND RUNNING ON PORT 8000")
server.serve_forever()
