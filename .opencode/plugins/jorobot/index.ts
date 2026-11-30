/**
 * joroBot — OpenChamber/OpenCode integration plugin (server part).
 *
 * Three jobs, all through the `context` hook (fires on every model dispatch):
 *   1. Heartbeat      — record chat activity so idle detection is real.
 *                       Skips the `jorobot-idle` agent so idle sessions do
 *                       not extend the quiet period they are meant to use.
 *   2. Capture        — snapshot the session transcript to
 *                       data/transcripts/<sessionID>.json for the ledger
 *                       (harvested by jorobot/harness/opencode.py).
 *   3. Steer          — inject active, model-scoped steering lines from the
 *                       ledger into the system prompt. Only lines accepted
 *                       via a significant paired test ever get here.
 *
 * Every step is defensive: joroBot must never break the host session.
 *
 * Ledger fields this file reads, and only these: `state.steering[].active`,
 * `state.steering[].model`, `state.steering[].text`. `model` must equal the
 * chat model id or the string "global". Python names those fields in
 * `jorobot/ledger/schema.py` (`SteeringRecord`). A rename on one side has
 * to land on the other in the same change.
 */
import { Plugin } from "@opencode/plugin"
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { join } from "node:path"

const IDLE_AGENT = "jorobot-idle"

function textOf(m: any): string {
  if (typeof m?.text === "string") return m.text
  if (Array.isArray(m?.parts)) {
    return m.parts
      .filter((p: any) => p?.type === "text" && typeof p.text === "string")
      .map((p: any) => p.text)
      .join("\n")
  }
  return ""
}

function roleOf(m: any): string {
  return m?.role ?? m?.info?.role ?? "unknown"
}

export default Plugin.define({
  id: "jorobot",
  async setup(ctx) {
    const projectDir = ctx.location.directory
    const dataDir = join(projectDir, "data")
    const transcriptDir = join(dataDir, "transcripts")
    const heartbeatFile = join(dataDir, "last_activity.json")
    const stateFile = join(dataDir, "state.json")

    // Register the idle-time optimizer agent so scheduled runs are
    // recognizable (heartbeat exclusion) and have a fixed charter.
    await ctx.agent.transform((editor) => {
      editor.update(IDLE_AGENT, (agent) => {
        agent.description =
          "joroBot idle-time optimizer: assesses prior sessions and improves steering"
        agent.mode = "primary"
        agent.system =
          "You run joroBot's idle-time self-improvement loop. " +
          "Execute `.venv/bin/python scripts/run_idle_session.py` " +
          "(add --dry-run when the JOROBOT_MODEL environment variable is unset) " +
          "from the project root, then summarize: diagnosis, accepted steering, " +
          "withdrawn candidates. Never modify source code or ledger state by hand."
      })
    })

    const registration = await ctx.session.hook("context", (event) => {
      const now = Date.now() / 1000

      // -- 1. heartbeat (worker activity only) ---------------------------
      if (event.agent !== IDLE_AGENT) {
        try {
          mkdirSync(dataDir, { recursive: true })
          writeFileSync(
            heartbeatFile,
            JSON.stringify({
              ts: now,
              agent: event.agent,
              sessionID: event.sessionID,
            }),
          )
        } catch {
          /* non-fatal */
        }
      }

      // -- 2. transcript snapshot for ledger harvest ---------------------
      try {
        mkdirSync(transcriptDir, { recursive: true })
        const messages = (event.messages ?? []).map((m: any) => ({
          role: roleOf(m),
          text: textOf(m),
        }))
        writeFileSync(
          join(transcriptDir, `${event.sessionID}.json`),
          JSON.stringify(
            {
              sessionID: event.sessionID,
              agent: event.agent,
              model: event.model?.id ?? "",
              updated_at: now,
              messages,
            },
            null,
            0,
          ),
        )
      } catch {
        /* non-fatal */
      }

      // -- 3. steering injection from the ledger --------------------------
      try {
        if (!existsSync(stateFile)) return
        const state = JSON.parse(readFileSync(stateFile, "utf8"))
        const modelId = event.model?.id ?? ""
        const lines = (state.steering ?? [])
          .filter((s: any) => s.active)
          .filter((s: any) => s.model === modelId || s.model === "global")
          .map((s: any) => `- ${s.text}`)
        if (lines.length > 0) {
          event.system.push({
            type: "text",
            text:
              "[joroBot learned steering — every line below passed a paired test]\n" +
              lines.join("\n"),
          })
        }
      } catch {
        /* non-fatal */
      }
    })

    return () => registration.dispose()
  },
})
