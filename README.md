# Maps Online

Unofficial, fan-made website for exploring Rainbow Six Siege maps in 3D with noclip. It is the
public companion to the desktop R6 Map Viewer: the same renderer, compiled to WebAssembly and
drawn with WebGPU on the visitor's own graphics card.

The site hosts **no game files**. Visitors pick a folder of maps converted by the desktop app
(`map.json` + `*.r6p`), and the browser reads it locally. Nothing is uploaded.

## Build and run

```bash
./build.sh          # release wasm into web/pkg (needs rustup's wasm32 target + wasm-bindgen-cli 0.2.130)
bun serve.ts        # http://127.0.0.1:8080/  (WebGPU needs localhost or https)
```

`web/` is the whole static site after the build; any static host can serve it.

## Layout

- `src/render.rs`, `src/*.wgsl`: renderer from the desktop viewer, on a plain canvas; the loader takes part files one by one
- `src/package.rs`: `.r6p` / `map.json` format (same as the desktop `package.rs`)
- `src/lib.rs`: wasm API (`Viewer`): loading, noclip camera, settings, object info
- `web/`: page, styling, EN/DE texts, folder picking and input

## Not done yet

- Converting maps straight from a game install in the browser (card 02 on the page)
