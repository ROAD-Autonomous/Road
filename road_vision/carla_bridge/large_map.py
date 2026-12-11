"""R34 item 4 (P0P1): large-map readiness for the harness. All switches default off (Town10HD_Opt unchanged).
- hero: bus blueprint role_name = 'hero' (large maps stream tiles / keep actors active around the hero)
- settings.spectator_as_ego = False (tiles follow the hero, not the free spectator camera)
- settings.tile_stream_distance / actor_active_distance (m), only when given
- map check: client.get_available_maps() before load_world; a missing map is a clear error, not a CARLA crash."""


def map_short(path):
    return path.rstrip("/").split("/")[-1]


def check_map(client, name):
    """-> the installed map path for `name` ('Town12' or '/Game/Carla/Maps/Town12/Town12'); SystemExit if missing."""
    avail = list(client.get_available_maps())
    want = map_short(name)
    hit = [m for m in avail if map_short(m) == want]
    if not hit:
        raise SystemExit(f"map {want!r} is not installed in this CARLA server. Installed: "
                         f"{sorted(map_short(m) for m in avail)}. Large maps (Town11/12/13/15) come as a separate "
                         f"AdditionalMaps package for CARLA 0.9.15 (extract into the CARLA root, then restart the server).")
    return hit[0]


def apply_settings(settings, large_map=False, tile_stream_distance=None, actor_active_distance=None):
    """Mutates and returns a carla.WorldSettings. Nothing changes unless large_map / a distance is given."""
    if large_map and hasattr(settings, "spectator_as_ego"):
        settings.spectator_as_ego = False
    if tile_stream_distance is not None:
        settings.tile_stream_distance = float(tile_stream_distance)
    if actor_active_distance is not None:
        settings.actor_active_distance = float(actor_active_distance)
    return settings


def set_hero(bp):
    """role_name = 'hero' on the ego blueprint (no-op when the blueprint has no role_name)."""
    if bp is not None and bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "hero")
    return bp
