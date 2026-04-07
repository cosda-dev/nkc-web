const http = require("node:http");
const { readFileSync, statSync, existsSync } = require("node:fs");
const { extname, join, normalize } = require("node:path");

const root = process.argv[2] ? normalize(process.argv[2]) : process.cwd();
const port = Number(process.argv[3] || 5173);

const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json; charset=utf-8",
  ".css": "text/css; charset=utf-8",
};

function send(res, status, body, type = "text/plain; charset=utf-8") {
  res.writeHead(status, {
    "Content-Type": type,
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host}`);
  let path = url.pathname === "/" ? "/index.html" : url.pathname;
  const filePath = join(root, path);

  if (!existsSync(filePath)) {
    send(res, 404, "not found");
    return;
  }

  const stat = statSync(filePath);
  if (stat.isDirectory()) {
    send(res, 403, "directory listing disabled");
    return;
  }

  const data = readFileSync(filePath);
  const type = mime[extname(filePath)] || "application/octet-stream";
  send(res, 200, data, type);
});

server.listen(port, () => {
  console.log(`nkc-web dev server: http://127.0.0.1:${port}/`);
  console.log(`root: ${root}`);
});
