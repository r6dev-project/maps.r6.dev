// Local static server for web/ (bun serve.ts). Plain files only; WebGPU needs localhost or https.
const root = import.meta.dir.replaceAll("\\", "/") + "/web/";
const port = Number(process.env.PORT ?? 8080);
Bun.serve({
  port,
  hostname: "127.0.0.1",
  async fetch(req) {
    let path = decodeURIComponent(new URL(req.url).pathname);
    if (path.endsWith("/")) path += "index.html";
    if (path.includes("..")) return new Response("bad path", { status: 400 });
    const file = Bun.file(root + path.slice(1));
    if (!(await file.exists())) return new Response("not found", { status: 404 });
    const headers: Record<string, string> = { "Cache-Control": "no-cache" };
    if (path.endsWith(".wasm")) headers["Content-Type"] = "application/wasm";
    return new Response(file, { headers });
  },
});
console.log(`Maps Online on http://127.0.0.1:${port}/`);
