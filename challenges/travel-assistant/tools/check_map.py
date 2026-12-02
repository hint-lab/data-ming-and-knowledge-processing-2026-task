r"""地图模式自检：配置、点位、真实道路路线。不写数据库。

用法：.\.venv\Scripts\python.exe cache\check_map.py [plan_id]
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import mapview, storage


async def main() -> int:
    cfg = mapview.map_config()
    print("== 地图配置 ==")
    print(f"  底图坐标系={cfg['tile_coord']}  数据坐标系={cfg['data_coord']}  缩放={cfg['min_zoom']}~{cfg['max_zoom']}")
    print(f"  路线服务={cfg['routing_provider']}  启用={cfg['routing_enabled']}")
    print(f"  路线 profile={cfg['mode_profiles']}")

    plan_id = sys.argv[1] if len(sys.argv) > 1 else None
    if not plan_id:
        plans = storage.list_plans()
        if not plans:
            print("FAIL: 没有计划可测")
            return 1
        plan_id = plans[0].plan_id
        print(f"\n== 使用计划 {plans[0].name} ({plan_id}) ==")

    data = await mapview.build_map(plan_id)
    print(f"\n== 地图数据 ==  来源={data['source']}  模式={data['mode_label']}")
    print(f"  点位 {len(data['points'])} 个，路线 {len(data['segments'])} 段")
    for p in data["points"]:
        print(f"    [{p['seq']}] D{p['day']} {p['start_time']:>7} {p['title']}  "
              f"({p['lat']:.5f},{p['lng']:.5f})  停留{p['stay_minutes']}分")
    print("  --- 路线 ---")
    for s in data["segments"]:
        print(f"    {s['from_title']} → {s['to_title']}: {s['distance_km']}km / "
              f"{s['duration_min']}分  折线{len(s['polyline'])}点  provider={s['provider']}"
              f"{'  [估算]' if s['estimated'] else ''}")
    if data["warnings"]:
        print("  --- 提示 ---")
        for w in data["warnings"]:
            print(f"    ! {w}")

    ok = True
    if not ROUTE_EXPECTED_OK(data):
        print("\nFAIL: 有路线退化为直线示意（路由服务不可用？）")
        ok = False
    if cfg["data_coord"] == "wgs84" and cfg["tile_coord"] == "gcj02":
        wlat, wlng = mapview.wgs84_to_gcj02(30.259, 120.148)
        back = mapview.gcj02_to_wgs84(wlat, wlng)
        drift = mapview.mock_data.haversine_km(30.259, 120.148, *back) * 1000
        print(f"\n== 坐标转换 ==\n  WGS(30.259,120.148) -> GCJ({wlat:.6f},{wlng:.6f}) -> 回推偏差 {drift:.3f} 米")
        if drift > 1.0:
            print("FAIL: GCJ-02 往返转换偏差过大")
            ok = False
    print("\nPASS: 地图模式后端自检通过" if ok else "\nFAIL")
    return 0 if ok else 1


def ROUTE_EXPECTED_OK(data) -> bool:
    if not data["segments"]:
        return True
    if not mapview.ROUTE_ENABLED:
        return True
    return any(not s["estimated"] for s in data["segments"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
