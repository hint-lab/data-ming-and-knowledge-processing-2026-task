"""Run the versioned Pyramid/Geoplot sample with two prepared environments."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import shutil
import subprocess
import time

from PIL import Image


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def coordinates(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data["type"] == "FeatureCollection" and "crs" not in data, "Expected RFC 7946 GeoJSON")
    require(len(data["features"]) == 2, "Expected two sample features")
    points = {}
    for feature in data["features"]:
        geometry = feature["geometry"]
        require(feature["type"] == "Feature" and geometry["type"] == "Point", "Expected a Point feature")
        points[feature["properties"]["name"]] = geometry["coordinates"]
    return points


def marker_centers(path):
    with Image.open(path) as source:
        require(source.format == "PNG", "Expected a valid PNG")
        image = source.convert("RGB")
    colors = {"A": (36, 85, 237), "B": (220, 50, 47)}
    pixels = {c: [] for c in colors.values()}
    for index, color in enumerate(image.get_flattened_data()):
        if color in pixels:
            pixels[color].append((index % image.width, index // image.width))
    centers = {}
    for key, color in colors.items():
        hits = pixels[color]
        require(len(hits) >= 25, f"Missing solid marker pixels for {key}")
        x, y = zip(*hits)
        require(max(x) - min(x) < 30 and max(y) - min(y) < 30, f"Unexpected marker spread for {key}")
        centers[key] = {"x": sum(x) / len(x), "y": sum(y) / len(y), "pixels": len(hits)}
    return {"size": list(image.size), "centers": centers}


def get(path, port):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", path, headers={"Cache-Control": "no-cache"})
        response = connection.getresponse()
        body = response.read()
        return {
            "request": f"GET http://127.0.0.1:{port}{path}",
            "request_headers": {"Cache-Control": "no-cache"},
            "status": response.status,
            "headers": dict(response.getheaders()),
            "body_bytes": len(body),
            "response_sha256": sha256(body).hexdigest(),
        }, body
    finally:
        connection.close()


def live_checks(root, web_python, web, plot, port):
    published = web / "map.png"
    recorded = []
    powershell = shutil.which("pwsh") or shutil.which("powershell")
    require(powershell, "PowerShell is required to run the template's handoff example")

    def check(label, route, status, expected=None):
        record, body = get(route, port)
        record.update(label=label, file_sha256=None)
        if published.exists():
            file = published.read_bytes()
            record.update(file_sha256=sha256(file).hexdigest(), matches_file=(file == body))
        if route == "/health":
            record["body_text"] = body.decode("ascii")
        recorded.append(record)
        write_json(root / "http.json", recorded)
        require(record["status"] == status, f"{label}: unexpected status {record['status']}")
        if expected is not None:
            require(expected == body, f"{label}: unexpected body")
        if status == 200 and route == "/map.png":
            require(record["headers"].get("Content-Type") == "image/png" and record["matches_file"],
                    f"{label}: unexpected Content-Type or file mismatch")

    with (root / "web.log").open("wb") as log:
        server = subprocess.Popen([web_python, "-u", str(web / "serve.py"), str(port)], cwd=web,
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 15
            while True:
                require(server.poll() is None, "Pyramid stopped during startup. See web.log")
                try:
                    check("health", "/health", 200, b"ok")
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
            check("before_handoff", "/map.png", 404)
            first, second = (plot / name for name in ("map-before.png", "map-after.png"))
            handoff = [powershell, "-NoProfile", "-File", str(root / "publish_map.ps1")]
            subprocess.run([*handoff, "-PlotPng", str(first), "-WebDirectory", str(web)], check=True)
            check("first_png", "/map.png", 200, first.read_bytes())
            subprocess.run([*handoff, "-PlotPng", str(second), "-WebDirectory", str(web)], check=True)
            check("second_png", "/map.png", 200, second.read_bytes())
            published.rename(web / "map-removed.png")
            check("after_removal", "/map.png", 404)
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            write_json(root / "server-exit.json", {"returncode": server.returncode, "stopped": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--plot-python", type=Path, required=True)
    parser.add_argument("--web-python", type=Path, required=True)
    parser.add_argument("--case-dir", type=Path, required=True, help="A path that does not exist yet")
    parser.add_argument("--port", type=int, default=6543)
    args = parser.parse_args()
    template = json.loads(args.template.read_text(encoding="utf-8"))
    require((template["id"], template["version"]) == ("pyramid-geoplot-point-map", "1.1.0"),
            "This reproduction uses template pyramid-geoplot-point-map 1.1.0")
    examples = {step["id"]: step["example"]["code"] for step in template["steps"] if "example" in step}
    root = args.case_dir.resolve()
    root.mkdir(parents=True)
    plot, web = (root / name for name in ("plot", "web"))
    plot.mkdir()
    web.mkdir()
    plot_python, web_python = (str(path.resolve()) for path in (args.plot_python, args.web_python))
    sample = plot / "points.geojson"
    sample.write_text(examples["sample"] + "\n", encoding="utf-8")
    (plot / "render_map.py").write_text(examples["plot"] + "\n", encoding="utf-8")
    (web / "serve.py").write_text(examples["web"] + "\n", encoding="utf-8")
    (root / "publish_map.ps1").write_text(examples["handoff"] + "\n", encoding="utf-8")
    before = coordinates(sample)
    require(before == {"A": [116.39, 39.91], "B": [116.42, 39.93]}, "Unexpected original sample")
    with (root / "plot.log").open("wb") as log:
        command = [plot_python, "-X", "utf8", str(plot / "render_map.py")]
        subprocess.run(command, cwd=plot, check=True, stdout=log, stderr=subprocess.STDOUT)
        shutil.copyfile(sample, plot / "points-before.geojson")
        (plot / "map.png").rename(plot / "map-before.png")
        changed = json.loads(sample.read_text(encoding="utf-8"))
        next(feature for feature in changed["features"] if feature["properties"]["name"] == "B")["geometry"][
            "coordinates"][0] = 116.44
        write_json(sample, changed)
        after = coordinates(sample)
        require(after == {"A": before["A"], "B": [116.44, 39.93]}, "Only B longitude should change")
        subprocess.run(command, cwd=plot, check=True, stdout=log, stderr=subprocess.STDOUT)
        shutil.copyfile(sample, plot / "points-after.geojson")
        (plot / "map.png").rename(plot / "map-after.png")
    first, second = (marker_centers(plot / f"map-{stage}.png") for stage in ("before", "after"))
    a1, b1 = first["centers"]["A"], first["centers"]["B"]
    a2, b2 = second["centers"]["A"], second["centers"]["B"]
    dx = b2["x"] - b1["x"]
    require(first["size"] == second["size"] and a1 == a2 and abs(b2["y"] - b1["y"]) <= 1
            and b1["x"] > a1["x"] and b1["y"] < a1["y"] and dx > 0,
            "Expected A unchanged and B to move right at the same height")
    write_json(root / "plot.json", {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "template": {"id": template["id"], "version": template["version"]},
        "coordinates_before": before,
        "coordinates_after": after,
        "png_before": first,
        "png_after": second,
        "b_delta_pixels": dx,
    })
    live_checks(root, web_python, web, plot, args.port)
    print(f"Sample verified. Evidence in {root}")


if __name__ == "__main__":
    main()
