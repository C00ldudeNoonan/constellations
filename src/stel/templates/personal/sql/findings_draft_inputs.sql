-- The sessions to draft findings for. Nothing else is ever sent to a model.
--
-- Put one session id per line in the list below, in single quotes with a
-- comma between them. The id is the `session_id` in the landed file, and the
-- part of its name after `claude-code-` or `codex-`. Take an id out when its
-- draft is written; a session that stays here is not sent twice.
SELECT session_id, text
FROM {{ ref('raw_transcripts') }}
WHERE session_id IN (
  'no-session-chosen-yet'
)
