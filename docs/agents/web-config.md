# web_config.py (the Gradio config editor)

`iopaint/web_config.py:save_config` builds the pydantic model from `locals()` (minus the Gradio-injected
`request`, which is not one of the components) and is wired to a long positional list of Gradio components, so
adding a config field means touching these together: the field in `iopaint/schema.py:ApiConfig` (inherited by
`WebConfig`), the `save_config` signature, the matching control in `build_demo`, the `save_btn.click` input list, and
`default_configs`; its label/help strings also need `web_config.*` keys in `iopaint/locales/*.json` (see
docs/agents/i18n.md). `build_demo(config_file, i18n)` assembles the `gr.Blocks` and `main()` only launches it, so tests
can serve it on a free port. `web_config.py` itself is a standalone Gradio config editor behind
`iopaint start-web-config` that shares nothing with the `web_app/` frontend, which is the UI actually served at `/`.

`hd_strategy` is the one field where `config.json` is a **default, not a lock**: `ApiConfig.hd_strategy` (`iopaint/schema.py`)
is read by `Api._inpaint_blocking` only when the incoming request leaves it blank, and `/api/v1/server-config` echoes it as
`hdStrategy` so the WebUI's General tab can label the "Follow server" option with the live value. The WebUI sends `""` for
that option and the picked strategy otherwise, so a browser choice overrides `config.json` per request; batch mode
(`iopaint run --config`) builds its own `InpaintRequest` and is unaffected. Adding or renaming this field still requires
the four `web_config.py` touchpoints above (it is editable there too).
