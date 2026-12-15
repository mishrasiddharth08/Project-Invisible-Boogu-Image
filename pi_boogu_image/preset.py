"""Add 'boogu' to Neo's existing UI Preset choices without changing its enum."""
from copy import copy, deepcopy
from functools import wraps
from pathlib import Path
from .lib import assets

NAME = "boogu"


def _preset_template(presets):
    """Keep the extension's option defaults on both Forge preset APIs."""
    if not hasattr(presets, "register_arch"):
        template = {}
        presets.register(template)
        return template

    from modules import shared
    values = {"forge_checkpoint_sd": "", "forge_additional_modules_sd": [],
              "forge_unet_storage_dtype_sd": "Automatic"}
    for mode in ("t2i", "t2i_hr", "i2i"):
        for field, value in dict(sampler="Euler", scheduler="Simple", step=20,
                                 cfg=7.0, width=1024, height=1024, batch_size=1).items():
            values[f"sd_{mode}_{field}"] = value
    return {key: shared.OptionInfo(value, key, section=(None, ""))
            for key, value in values.items()}


def _register_native(presets, opts, name):
    """Register a Neo 2.34 preset without changing the built-in architecture enum."""
    from modules import script_callbacks

    def register_at_ui():
        if name in presets.PresetArch.choices():
            return

        def sampling(mode):
            return {field: opts.data[f"{name}_{mode}_{field}"]
                    for field in ("sampler", "scheduler", "step", "cfg", "width", "height", "batch_size")}

        presets.register_arch(name, dict(name=name, arch=name, t2i=sampling("t2i"),
                                         hr=sampling("t2i_hr"), i2i=sampling("i2i")))
        models = opts.data.setdefault("forge_preset_models", {}).setdefault(name, {})
        for field, prefix in (("checkpoint", "forge_checkpoint"), ("modules", "forge_additional_modules"),
                              ("dtype", "forge_unet_storage_dtype")):
            value = opts.data.get(f"{prefix}_{name}")
            if value:
                models.setdefault(field, value)

    script_callbacks.on_ui_settings(register_at_ui, name="preset-" + name)


def install():
    try:
        from modules import shared
        from modules_forge import presets
        arch = presets.PresetArch
        original = arch.choices
        if not hasattr(presets, "register_arch") and not getattr(original, "_boogu_invisible", False):
            @wraps(original)
            def choices(*args, **kwargs):
                result = list(original(*args, **kwargs))
                if NAME not in result:
                    result.append(NAME)
                return result
            choices._boogu_invisible = True
            arch.choices = staticmethod(choices)
        template = _preset_template(presets)
        for key, info in template.items():
            if key.startswith("sd_"):
                target = NAME + key[2:]
            elif key in ("forge_checkpoint_sd", "forge_additional_modules_sd", "forge_unet_storage_dtype_sd"):
                target = key[:-2] + NAME
            else:
                continue
            if target in shared.opts.data_labels:
                continue
            cloned = copy(info)
            cloned.default = deepcopy(info.default)
            if getattr(cloned, "section", (None,))[0] == "ui_sd":
                cloned.section = ("ui_boogu", "BOOGU")
            if target.endswith("_sampler"):
                cloned.default = "Euler"
            elif target.endswith("_scheduler"):
                cloned.default = "Simple"
            elif target.endswith("_step"):
                cloned.default = 4
            elif target.endswith("_cfg"):
                cloned.default = 1.0
            elif target.endswith(("_width", "_height")):
                cloned.default = 1024
            shared.opts.add_option(target, cloned)
        available = assets.scan()
        preferred = sorted(available, key=lambda a: (a.trunk != "turbo", "hotfix" not in str(a.path),
                                                     a.quant != "int8_convrot", a.quant != "fp8_scaled", str(a.path)))
        from .forge import selected
        current = selected()
        stored = selected(name=shared.opts.data.get("forge_checkpoint_boogu", "")) if shared.opts.data.get("forge_checkpoint_boogu") else None
        choice = stored or current or (preferred[0] if preferred else None)
        if choice is not None:
            from modules import sd_models
            ci = next((c for c in sd_models.checkpoints_list.values()
                       if Path(c.filename).resolve() == choice.path.resolve()), None)
            if ci is not None:
                shared.opts.data["forge_checkpoint_boogu"] = ci.name
            turbo = "turbo" in choice.trunk
            for mode in ("t2i", "i2i"):
                shared.opts.data.setdefault(f"boogu_{mode}_step", 4 if turbo else 28)
                shared.opts.data.setdefault(f"boogu_{mode}_cfg", 1.0 if turbo else 4.0)
        # The official loader resolves validated shared components itself.
        # Never carry an unrelated preset's Flux2 VAE or text encoder into Boogu.
        shared.opts.data.setdefault("forge_additional_modules_boogu", [])
        if hasattr(presets, "register_arch"):
            _register_native(presets, shared.opts, NAME)
        print("[Invisible-Boogu] UI Preset 'boogu' registered")
        return True
    except Exception as error:
        print(f"[Invisible-Boogu] UI Preset unavailable: {error}")
        return False
