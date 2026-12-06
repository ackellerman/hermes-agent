"""Tests for the Discord server introspection and management tool."""

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tools.discord_tool import (
    DiscordAPIError,
    _ACTIONS,
    _ADMIN_ACTIONS,
    _CORE_ACTIONS,
    _available_actions,
    _fetch_capabilities,
    _discord_request,
    _get_bot_token,
    _load_allowed_actions_config,
    _reset_capability_cache,
    check_discord_tool_requirements,
    discord_admin_handler,
    discord_core,
    get_dynamic_schema_admin,
    get_dynamic_schema_core,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_urlopen(response_data, status=200):
    """Create a mock for urllib.request.urlopen."""
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.read.return_value = json.dumps(response_data).encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


# ---------------------------------------------------------------------------
# Token / check_fn
# ---------------------------------------------------------------------------

class TestCheckRequirements:
    @pytest.mark.parametrize("token, expected", [(None, False), ("test-token-123", True)])
    def test_requirements_follow_token(self, monkeypatch, token, expected):
        if token is None:
            monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        else:
            monkeypatch.setenv("DISCORD_BOT_TOKEN", token)
        assert check_discord_tool_requirements() is expected

    def test_get_bot_token(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "  my-token  ")
        assert _get_bot_token() == "my-token"

    def test_multiplex_scope_token_wins_over_process_environment(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope(
            {"DISCORD_BOT_TOKEN": "  active-profile-token  "}
        )
        try:
            assert _get_bot_token() == "active-profile-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_multiplex_scope_missing_token_fails_closed(self, monkeypatch):
        from agent import secret_scope
        from tools.registry import invalidate_check_fn_cache, registry

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        invalidate_check_fn_cache()
        try:
            assert _get_bot_token() is None
            assert check_discord_tool_requirements() is False
            assert registry.get_definitions({"discord", "discord_admin"}) == []
        finally:
            invalidate_check_fn_cache()
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_non_multiplex_scope_miss_keeps_environment_compatibility(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "process-token")
        secret_scope.set_multiplex_active(False)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            assert _get_bot_token() == "process-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)

    def test_gateway_tool_prompt_gate_uses_active_profile_token(self, monkeypatch):
        from agent import secret_scope
        from gateway.session import _discord_tools_loaded

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            with patch("hermes_cli.config.load_config") as load_config:
                assert _discord_tools_loaded() is False
                load_config.assert_not_called()
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

# ---------------------------------------------------------------------------
# Channel type names
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Discord API request helper
# ---------------------------------------------------------------------------

class TestDiscordRequest:
    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_get_request(self, mock_urlopen_fn):
        mock_urlopen_fn.return_value = _mock_urlopen({"ok": True})
        result = _discord_request("GET", "/test", "token123")
        assert result == {"ok": True}

        # Verify the request was constructed correctly
        call_args = mock_urlopen_fn.call_args
        req = call_args[0][0]
        assert "https://discord.com/api/v10/test" in req.full_url
        assert req.get_header("Authorization") == "Bot token123"
        assert req.get_method() == "GET"


    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_response_body_size_limit(self, mock_urlopen_fn, monkeypatch):
        monkeypatch.setattr("tools.discord_tool._DISCORD_RESPONSE_BODY_MAX_BYTES", 8)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"x" * 9
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen_fn.return_value = mock_resp

        with pytest.raises(DiscordAPIError) as exc_info:
            _discord_request("GET", "/test", "tok")

        assert exc_info.value.status == 502
        assert "response body exceeded 8 bytes" in exc_info.value.body
        mock_resp.read.assert_called_once_with(9)


# ---------------------------------------------------------------------------
# Main handler: validation
# ---------------------------------------------------------------------------

class TestDiscordServerValidation:
    def test_no_token(self, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "DISCORD_BOT_TOKEN" in result["error"]


    def test_missing_multiple_params(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(action="add_role"))
        assert "error" in result
        assert "guild_id" in result["error"]
        assert "user_id" in result["error"]
        assert "role_id" in result["error"]


# ---------------------------------------------------------------------------
# Action: list_channels
# ---------------------------------------------------------------------------

class TestListChannels:
    @patch("tools.discord_tool._discord_request")
    def test_list_channels_organized(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "10", "name": "General", "type": 4, "position": 0, "parent_id": None},
            {"id": "11", "name": "chat", "type": 0, "position": 0, "parent_id": "10", "topic": "Main chat", "nsfw": False},
            {"id": "12", "name": "voice", "type": 2, "position": 1, "parent_id": "10", "topic": None, "nsfw": False},
            {"id": "13", "name": "no-category", "type": 0, "position": 0, "parent_id": None, "topic": None, "nsfw": False},
        ]
        result = json.loads(discord_admin_handler(action="list_channels", guild_id="111"))
        assert result["total_channels"] == 3  # excludes the category itself
        groups = result["channel_groups"]
        # Uncategorized first
        assert groups[0]["category"] is None
        assert len(groups[0]["channels"]) == 1
        assert groups[0]["channels"][0]["name"] == "no-category"
        # Then the category
        assert groups[1]["category"]["name"] == "General"
        assert len(groups[1]["channels"]) == 2


# ---------------------------------------------------------------------------
# Action: list_roles
# ---------------------------------------------------------------------------

class TestListRoles:
    @patch("tools.discord_tool._discord_request")
    def test_list_roles_sorted(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "1", "name": "@everyone", "position": 0, "color": 0, "mentionable": False, "managed": False, "hoist": False},
            {"id": "2", "name": "Admin", "position": 2, "color": 16711680, "mentionable": True, "managed": False, "hoist": True},
            {"id": "3", "name": "Mod", "position": 1, "color": 255, "mentionable": True, "managed": False, "hoist": True},
        ]
        result = json.loads(discord_admin_handler(action="list_roles", guild_id="111"))
        assert result["count"] == 3
        # Should be sorted by position descending
        assert result["roles"][0]["name"] == "Admin"
        assert result["roles"][0]["color"] == "#ff0000"
        assert result["roles"][1]["name"] == "Mod"
        assert result["roles"][2]["name"] == "@everyone"


# ---------------------------------------------------------------------------
# Action: search_members
# ---------------------------------------------------------------------------

class TestSearchMembers:
    @patch("tools.discord_tool._discord_request")
    def test_search_members_limit_capped(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = []
        discord_core(action="search_members", guild_id="111", query="x", limit=200)
        call_params = mock_req.call_args[1]["params"]
        assert call_params["limit"] == "100"  # Capped at 100


# ---------------------------------------------------------------------------
# Action: fetch_messages
# ---------------------------------------------------------------------------

class TestFetchMessages:
    @patch("tools.discord_tool._discord_request")
    def test_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {
                "id": "1001",
                "content": "Hello world",
                "author": {"id": "42", "username": "user1", "global_name": "User One", "bot": False},
                "timestamp": "2024-01-01T12:00:00Z",
                "edited_timestamp": None,
                "attachments": [],
                "pinned": False,
            },
        ]
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert result["count"] == 1
        assert result["messages"][0]["content"] == "Hello world"
        assert result["messages"][0]["author"]["username"] == "user1"


# ---------------------------------------------------------------------------
# Action: create_thread
# ---------------------------------------------------------------------------

class TestCreateThread:
    """create_thread discriminates forum vs text by CHANNEL TYPE.

    For a non-anchored create_thread the handler first GETs the channel to
    learn its type (15 == GUILD_FORUM), then POSTs the appropriate body. So
    these tests drive ``_discord_request`` with a two-call side_effect:
    [channel object, created thread].
    """

    @patch("tools.discord_tool._discord_request")
    def test_create_standalone_thread(self, mock_req, monkeypatch):
        """Non-forum channel (type 0) → text-thread path (type 11, no message)."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "11", "type": 0},               # GET channel
            {"id": "800", "name": "New Thread"},   # POST thread
        ]
        result = json.loads(discord_core(action="create_thread", channel_id="11", name="New Thread"))
        assert result["success"] is True
        assert result["thread_id"] == "800"
        # First call inspects the channel type.
        assert mock_req.call_args_list[0].args == ("GET", "/channels/11", "test-token")
        # Second call creates the text thread.
        post_call = mock_req.call_args_list[1]
        assert post_call.args == ("POST", "/channels/11/threads", "test-token")
        assert post_call.kwargs["body"] == {
            "name": "New Thread", "auto_archive_duration": 1440, "type": 11,
        }

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_from_message(self, mock_req, monkeypatch):
        """Anchored create (message_id) is unambiguous — no channel pre-fetch."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "801", "name": "Discussion"}
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Discussion", message_id="1001",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages/1001/threads", "test-token",
            body={"name": "Discussion", "auto_archive_duration": 1440},
        )

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_adds_requested_user_as_member(self, mock_req, monkeypatch):
        """A standalone thread starts with the bot as its only member; user_id must be added."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [{"id": "11", "type": 0}, {"id": "802", "name": "Owned"}, None]
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Owned", user_id="42",
        ))
        assert result["success"] is True
        assert result["user_added_as_thread_member"] is True
        mock_req.assert_any_call("PUT", "/channels/802/thread-members/42", "test-token")

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_survives_failed_member_add(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "11", "type": 0}, {"id": "803", "name": "Owned"}, DiscordAPIError(403, "{}")]
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Owned", user_id="42",
        ))
        assert result["success"] is True
        assert result["user_added_as_thread_member"] is False

    @patch("tools.discord_tool._discord_request")
    def test_forum_post_adds_member_after_the_forum_path(self, mock_req, monkeypatch):
        """The thread-membership fix must survive the forum discriminator, not be
        shadowed by it: a forum post created for a human adds them too."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [{"id": "55", "type": 15}, {"id": "900", "name": "Post"}, None]
        result = json.loads(discord_core(
            action="create_thread", channel_id="55", name="Post", user_id="42",
        ))
        assert result["user_added_as_thread_member"] is True
        mock_req.assert_any_call("PUT", "/channels/900/thread-members/42", "test-token")

    @patch("tools.discord_tool._discord_request")
    def test_forum_post_message_and_tags_reach_the_api(self, mock_req, monkeypatch):
        """#37666's case, carried onto the channel-type discriminator below.

        The opening content and the tag ids ride in the create body of a forum post.
        """
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [{"id": "55", "type": 15}, {"id": "802", "name": "Forum Post"}]
        result = json.loads(discord_core(
            action="create_thread", channel_id="55", name="Forum Post",
            content="Opening content", applied_tags=["9001", "9002"],
        ))
        assert result["success"] is True
        post_call = mock_req.call_args_list[1]
        assert post_call.args == ("POST", "/channels/55/threads", "test-token")
        assert post_call.kwargs["body"] == {
            "name": "Forum Post",
            "auto_archive_duration": 1440,
            "message": {"content": "Opening content"},
            "applied_tags": ["9001", "9002"],
        }

    @patch("tools.discord_tool._discord_request")
    def test_message_and_tags_ignored_when_anchored_to_a_message(self, mock_req, monkeypatch):
        # Threads anchored to an existing message take their opening content from
        # that message; Discord rejects `message`/`applied_tags` on that route.
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "803", "name": "Discussion"}
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Discussion", message_id="1001",
            content="Opening content", applied_tags=["9001"],
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages/1001/threads", "test-token",
            body={"name": "Discussion", "auto_archive_duration": 1440},
        )

    @patch("tools.discord_tool._discord_request")
    def test_create_forum_post_with_applied_tags(self, mock_req, monkeypatch):
        """Forum channel (type 15) with tags → message-object body + applied_tags,
        and NO type:11 field."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "55", "type": 15},              # GET channel → forum
            {"id": "900", "name": "Bug report"},   # POST thread
        ]
        result = json.loads(discord_core(
            action="create_thread", channel_id="55", name="Bug report",
            applied_tags=["111", "222"], content="It broke",
        ))
        assert result["success"] is True
        assert result["thread_id"] == "900"
        post_call = mock_req.call_args_list[1]
        assert post_call.args == ("POST", "/channels/55/threads", "test-token")
        assert post_call.kwargs["body"] == {
            "name": "Bug report",
            "auto_archive_duration": 1440,
            "message": {"content": "It broke"},
            "applied_tags": ["111", "222"],
        }

    @patch("tools.discord_tool._discord_request")
    def test_create_forum_post_without_tags(self, mock_req, monkeypatch):
        """Regression: a TAGLESS forum post (type 15, no applied_tags) must
        still use the message-object endpoint — a forum REJECTS the text-style
        'Start Thread' call, so this is the previously-broken case. Content
        falls back to the thread name; no applied_tags key, no type:11."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "55", "type": 15},          # GET channel → forum
            {"id": "910", "name": "Topic"},    # POST thread
        ]
        result = json.loads(discord_core(
            action="create_thread", channel_id="55", name="Topic",
        ))
        assert result["success"] is True
        assert result["thread_id"] == "910"
        body = mock_req.call_args_list[1].kwargs["body"]
        assert body["message"] == {"content": "Topic"}   # defaulted to name
        assert "applied_tags" not in body               # tags optional, none given
        assert "type" not in body                       # not a text thread

    @patch("tools.discord_tool._discord_request")
    def test_create_media_post_uses_message_body(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "56", "type": 16},
            {"id": "911", "name": "Media post"},
        ]
        discord_core(action="create_thread", channel_id="56", name="Media post")
        body = mock_req.call_args_list[1].kwargs["body"]
        assert body["message"] == {"content": "Media post"}
        assert "type" not in body

    @patch("tools.discord_tool._discord_request")
    def test_create_forum_post_defaults_content_to_name(self, mock_req, monkeypatch):
        """Forum post with tags but no content → content falls back to name."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "55", "type": 15},          # GET channel → forum
            {"id": "901", "name": "Topic"},    # POST thread
        ]
        discord_core(
            action="create_thread", channel_id="55", name="Topic",
            applied_tags=["111"],
        )
        body = mock_req.call_args_list[1].kwargs["body"]
        assert body["message"] == {"content": "Topic"}
        assert body["applied_tags"] == ["111"]
        assert "type" not in body

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_text_channel_ignores_tags(self, mock_req, monkeypatch):
        """Regression guard: a non-forum channel (type 0) always takes the text
        path (type 11, no message object) — even if applied_tags is passed."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "11", "type": 0},           # GET channel → text
            {"id": "802", "name": "Plain"},    # POST thread
        ]
        discord_core(action="create_thread", channel_id="11", name="Plain")
        post_call = mock_req.call_args_list[1]
        assert post_call.args == ("POST", "/channels/11/threads", "test-token")
        body = post_call.kwargs["body"]
        assert body == {"name": "Plain", "auto_archive_duration": 1440, "type": 11}
        assert "message" not in body
        assert "applied_tags" not in body

    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_forum_post_tags_reach_the_http_body(self, mock_urlopen, monkeypatch):
        """Hermetic wire test: the tag ids survive all the way into the JSON that
        urllib sends (patched at ``urlopen``, one layer below ``_discord_request``).

        The mocks above prove the handler→request contract; this proves the
        serialized request body that Discord would actually receive.
        """
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        sent: list[Any] = []
        responses = [{"id": "55", "type": 15}, {"id": "900", "name": "Bug report"}]

        def _fake_urlopen(req, timeout=None):
            data = req.data
            sent.append(json.loads(data.decode("utf-8")) if data is not None else None)
            return _mock_urlopen(responses[len(sent) - 1])

        mock_urlopen.side_effect = _fake_urlopen
        result = json.loads(discord_core(
            action="create_thread", channel_id="55", name="Bug report",
            content="It broke", applied_tags=["111", "222"],
        ))
        assert result["thread_id"] == "900"
        assert sent[-1] == {
            "name": "Bug report",
            "auto_archive_duration": 1440,
            "message": {"content": "It broke"},
            "applied_tags": ["111", "222"],
        }


# ---------------------------------------------------------------------------
# Actions: send_message / react / archive_thread / add_thread_member
# ---------------------------------------------------------------------------

class TestMessagingActions:
    @patch("tools.discord_tool._discord_request")
    def test_send_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "500", "channel_id": "11"}
        result = json.loads(discord_core(action="send_message", channel_id="11", content="hello"))
        assert result == {"success": True, "message_id": "500", "channel_id": "11"}
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages", "test-token", body={"content": "hello"})

    @patch("tools.discord_tool._discord_request")
    def test_send_message_as_reply(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "501", "channel_id": "11"}
        discord_core(action="send_message", channel_id="11", content="hi", message_id="9")
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages", "test-token",
            body={"content": "hi", "message_reference": {"message_id": "9"}})

    @patch("tools.discord_tool._discord_request")
    def test_react_url_encodes_emoji(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_core(
            action="react", channel_id="11", message_id="9", emoji="\U0001F44D"))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PUT", "/channels/11/messages/9/reactions/%F0%9F%91%8D/@me", "test-token")

    @patch("tools.discord_tool._discord_request")
    def test_archive_thread_archives_without_locking(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {}
        result = json.loads(discord_core(action="archive_thread", channel_id="77"))
        assert result["success"] is True
        # `locked` must never be sent: the user reopens threads by hand.
        mock_req.assert_called_once_with(
            "PATCH", "/channels/77", "test-token", body={"archived": True})

    @patch("tools.discord_tool._discord_request")
    def test_archive_thread_can_reopen(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {}
        discord_core(action="archive_thread", channel_id="77", archived=False)
        mock_req.assert_called_once_with(
            "PATCH", "/channels/77", "test-token", body={"archived": False})

    @patch("tools.discord_tool._discord_request")
    def test_add_thread_member(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_core(
            action="add_thread_member", channel_id="77", user_id="42"))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PUT", "/channels/77/thread-members/42", "test-token")

    @patch("tools.discord_tool._discord_request")
    def test_edit_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "500"}
        result = json.loads(discord_admin_handler(
            action="edit_message", channel_id="11", message_id="500", content="fixed"))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/channels/11/messages/500", "test-token", body={"content": "fixed"})

    @patch("tools.discord_tool._discord_request")
    def test_edit_message_refuses_foreign_message(self, mock_req, monkeypatch):
        """The bot-author guard is Discord's: editing another user's message is a 403.

        The handler must surface it as an error carrying the edit-own-messages hint —
        never report success.
        """
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = DiscordAPIError(403, '{"message": "Cannot edit a message authored by another user", "code": 50005}')
        result = json.loads(discord_admin_handler(
            action="edit_message", channel_id="11", message_id="500", content="fixed"))
        assert "error" in result
        assert "Only messages the bot itself authored can be edited." in result["error"]
        assert "50005" in result["error"]  # raw body preserved
        mock_req.assert_called_once_with(
            "PATCH", "/channels/11/messages/500", "test-token", body={"content": "fixed"})


# ---------------------------------------------------------------------------
# Action: list_forum_tags
# ---------------------------------------------------------------------------

class TestListForumTags:
    @patch("tools.discord_tool._discord_request")
    def test_list_forum_tags(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {
            "id": "55",
            "type": 15,
            "available_tags": [
                {"id": "111", "name": "bug", "moderated": False, "emoji_id": None, "emoji_name": "🐛"},
                {"id": "222", "name": "staff-only", "moderated": True, "emoji_id": "999", "emoji_name": None},
            ],
        }
        result = json.loads(discord_core(action="list_forum_tags", channel_id="55"))
        assert result["success"] is True
        assert result["channel_id"] == "55"
        assert result["available_tags"] == [
            {"id": "111", "name": "bug", "emoji": "🐛", "moderated": False},
            {"id": "222", "name": "staff-only", "emoji": "999", "moderated": True},
        ]
        mock_req.assert_called_once_with("GET", "/channels/55", "test-token")

    @patch("tools.discord_tool._discord_request")
    def test_list_forum_tags_no_tags(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "55", "type": 15}  # available_tags absent
        result = json.loads(discord_core(action="list_forum_tags", channel_id="55"))
        assert result["available_tags"] == []


# ---------------------------------------------------------------------------
# Action: set_thread_tags
# ---------------------------------------------------------------------------

class TestSetThreadTags:
    @patch("tools.discord_tool._discord_request")
    def test_set_thread_tags(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "900", "applied_tags": ["111", "222"]}
        result = json.loads(discord_admin_handler(
            action="set_thread_tags", channel_id="900", applied_tags=["111", "222"],
        ))
        assert result["success"] is True
        assert result["thread_id"] == "900"
        assert result["applied_tags"] == ["111", "222"]
        mock_req.assert_called_once_with(
            "PATCH", "/channels/900", "test-token",
            body={"applied_tags": ["111", "222"]},
        )

    @patch("tools.discord_tool._discord_request")
    def test_set_thread_tags_empty_clears(self, mock_req, monkeypatch):
        """An empty applied_tags list is a valid 'clear all tags' request and
        must not be rejected as a missing param."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "900", "applied_tags": []}
        result = json.loads(discord_admin_handler(
            action="set_thread_tags", channel_id="900", applied_tags=[],
        ))
        assert "error" not in result
        assert result["applied_tags"] == []
        mock_req.assert_called_once_with(
            "PATCH", "/channels/900", "test-token", body={"applied_tags": []},
        )

    def test_set_thread_tags_requires_channel_id(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="set_thread_tags", applied_tags=["1"],
        ))
        assert "error" in result
        assert "channel_id" in result["error"]


# ---------------------------------------------------------------------------
# Action: rename_thread
# ---------------------------------------------------------------------------

class TestRenameThread:
    """A post's title is set with one PATCH, after a type check.

    The seat that needs this (an agent retitling a post it opened) carries the
    CORE `discord` tool only, so the action has to live there.
    """

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_sets_the_name_and_reports_the_readback(self, mock_req, monkeypatch):
        """The PATCH response is the readback: the name Discord stored."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "900", "type": 11, "name": "old title"},
            {"id": "900", "type": 11, "name": "Rover NGSS — Spark Design Draft 3"},
        ]
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900",
            name="Rover NGSS — Spark Design Draft 3",
        ))
        assert result["success"] is True
        assert result["thread_id"] == "900"
        assert result["name"] == "Rover NGSS — Spark Design Draft 3"
        assert result["name_verified"] is True
        # GET first (is it a thread?), then the PATCH that sets the title.
        assert mock_req.call_args_list[0].args[:2] == ("GET", "/channels/900")
        assert mock_req.call_args_list[1].args[:2] == ("PATCH", "/channels/900")
        assert mock_req.call_args_list[1].kwargs["body"] == {
            "name": "Rover NGSS — Spark Design Draft 3"}

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_reports_the_servers_name_not_the_sent_one(self, mock_req, monkeypatch):
        """If Discord trims the name, the result says what is live, not what we asked for."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "900", "type": 11, "name": "old"},
            {"id": "900", "name": "Trimmed by the server"},
        ]
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="Something longer",
        ))
        assert result["name"] == "Trimmed by the server"

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_truncates_at_the_100_utf16_unit_cap(self, mock_req, monkeypatch):
        """A title assembled from a filename must not earn a 400.

        Measured in UTF-16 units, the unit the platform adapter measures this field
        in and the stricter reading of Discord's "1-100 characters" — so the cut is
        never under-budget on an emoji title, and never leaves a trailing space.
        """
        from gateway.platforms.base import utf16_len
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "900", "type": 11, "name": "old"},
            {"id": "900", "name": "x" * 100},
        ]
        json.loads(discord_core(action="rename_thread", channel_id="900", name="word " * 40))
        sent = mock_req.call_args.kwargs["body"]["name"]
        assert utf16_len(sent) <= 100
        assert not sent.endswith(" ")          # the collapse invariant survives the cut
        assert sent.startswith("word word")    # and the text is what was asked for
        # 80 astral emoji are 160 UTF-16 units: a code-point cap would have sent 80.
        mock_req.side_effect = [{"id": "900", "type": 11}, {"id": "900", "name": "ok"}]
        json.loads(discord_core(action="rename_thread", channel_id="900", name="🎨" * 80))
        sent = mock_req.call_args.kwargs["body"]["name"]
        assert utf16_len(sent) <= 100
        assert len(sent) < 80

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_collapses_whitespace(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [{"id": "900", "type": 11}, {"id": "900", "name": "A B"}]
        discord_core(action="rename_thread", channel_id="900", name="  A\n\t B  ")
        assert mock_req.call_args.kwargs["body"] == {"name": "A B"}

    def test_rename_thread_requires_a_name(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_core(action="rename_thread", channel_id="900"))
        assert "error" in result
        assert "Missing required parameters" in result["error"]
        assert "name" in result["error"]

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_a_blank_name(self, mock_req, monkeypatch):
        """Whitespace only passes the required-param check; it must not reach Discord."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="   ",
        ))
        assert "error" in result
        assert "non-space" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_403_names_manage_threads(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "900", "type": 11},
            DiscordAPIError(403, '{"message": "Missing Permissions", "code": 50001}'),
        ]
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="Title",
        ))
        assert "error" in result
        assert "MANAGE_THREADS" in result["error"]
        assert "cannot view" in result["error"]      # the probe-side cause, not just a permission
        assert "so this is a thread permission" not in result["error"]
        assert "50001" in result["error"]      # raw body preserved

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_a_plain_channel(self, mock_req, monkeypatch):
        """PATCH /channels/{id} would rename a server channel; the type probe stops it."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "11", "type": 0, "name": "general"}
        result = json.loads(discord_core(
            action="rename_thread", channel_id="11", name="renamed",
        ))
        assert "error" in result
        assert "not a thread" in result["error"]
        assert mock_req.call_count == 1          # the probe only — no PATCH

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_a_forum_channel(self, mock_req, monkeypatch):
        """A FORUM channel (15) is the container; its posts are the threads."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "55", "type": 15, "name": "support"}
        result = json.loads(discord_core(
            action="rename_thread", channel_id="55", name="renamed",
        ))
        assert "error" in result
        assert "forum" in result["error"]
        assert mock_req.call_count == 1

    def test_rename_thread_is_in_the_core_tool(self):
        """An admin-only action would not have fixed the seat that hit the wall."""
        assert "rename_thread" in _CORE_ACTIONS

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_accepts_a_real_shaped_thread_probe(self, mock_req, monkeypatch):
        """Discord always returns thread_metadata on a thread; the guard must read it,
        not treat its presence as 'archived'."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [
            {"id": "900", "type": 11, "name": "old", "parent_id": "55", "owner_id": "77",
             "thread_metadata": {"archived": False, "auto_archive_duration": 1440,
                                 "archive_timestamp": "2026-11-01T00:00:00Z", "locked": False}},
            {"id": "900", "name": "Title"},
        ]
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="Title",
        ))
        assert result["success"] is True
        assert result["name_verified"] is True
        assert mock_req.call_args_list[1].args[:2] == ("PATCH", "/channels/900")

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_a_lone_surrogate(self, mock_req, monkeypatch):
        """A JSON-legal half-emoji cannot be UTF-16 encoded; refuse it, do not raise."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "900", "type": 11, "name": "old"}
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="\ud83c",
        ))
        assert "error" in result
        assert "surrogate" in result["error"]
        assert mock_req.call_count == 1        # the probe only

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_does_not_call_a_sent_name_verified(self, mock_req, monkeypatch):
        """An empty PATCH response must not read as a readback of the new title."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = [{"id": "900", "type": 11, "name": "old"}, {}]
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="Title",
        ))
        assert result["success"] is True
        assert result["name_verified"] is False
        assert result["name_sent"] == "Title"
        assert "name" not in result

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_an_archived_thread(self, mock_req, monkeypatch):
        """Edits on archived threads fail 50083; say so with the call that unblocks it."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {
            "id": "900", "type": 11, "name": "old",
            "thread_metadata": {"archived": True, "archive_timestamp": "2026-01-01T00:00:00Z"},
        }
        result = json.loads(discord_core(
            action="rename_thread", channel_id="900", name="Title",
        ))
        assert "error" in result
        assert "archived" in result["error"]
        assert "archived=false" in result["error"]
        assert mock_req.call_count == 1          # the probe only — no PATCH, no reopen

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_fails_closed_without_a_type(self, mock_req, monkeypatch):
        """A channel object with no usable type must refuse, not fall through to PATCH."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        for probe in ({}, {"id": "900"}, {"id": "900", "type": None}, {"id": "900", "type": "11"}):
            mock_req.reset_mock()
            mock_req.return_value = probe
            result = json.loads(discord_core(
                action="rename_thread", channel_id="900", name="Title",
            ))
            assert "error" in result, probe
            assert "not a thread" in result["error"], probe
            assert mock_req.call_count == 1, probe

    @patch("tools.discord_tool._discord_request")
    def test_rename_thread_refuses_a_visually_blank_name(self, mock_req, monkeypatch):
        """A zero-width-only title is blank to a reader; the guard must catch it."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        for name in ("\u200b", "\u200b\u200c", " \u200d "):
            result = json.loads(discord_core(
                action="rename_thread", channel_id="900", name=name,
            ))
            assert "error" in result, repr(name)
            assert "non-space" in result["error"], repr(name)
        mock_req.assert_not_called()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @patch("tools.discord_tool._discord_request")
    def test_api_error_handled(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = DiscordAPIError(403, '{"message": "Missing Access"}')
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "403" in result["error"]

    @patch("tools.discord_tool._discord_request")
    def test_unexpected_error_handled_core(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = RuntimeError("something broke")
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert "error" in result
        assert "something broke" in result["error"]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

class TestRegistration:

    def test_all_actions_covered(self):
        """Core + admin actions should cover all known actions."""
        assert set(_CORE_ACTIONS.keys()) | set(_ADMIN_ACTIONS.keys()) == set(_ACTIONS.keys())
        assert set(_CORE_ACTIONS.keys()) & set(_ADMIN_ACTIONS.keys()) == set()

    def test_forum_tag_actions_in_correct_schemas(self):
        """list_forum_tags is read-only → CORE; set_thread_tags mutates → ADMIN."""
        from tools.registry import registry
        core_actions = set(
            registry._tools["discord"].schema["parameters"]["properties"]["action"]["enum"]
        )
        admin_actions = set(
            registry._tools["discord_admin"].schema["parameters"]["properties"]["action"]["enum"]
        )
        assert "list_forum_tags" in core_actions
        assert "list_forum_tags" not in admin_actions
        assert "set_thread_tags" in admin_actions
        assert "set_thread_tags" not in core_actions

    def test_applied_tags_and_content_properties_present(self):
        from tools.registry import registry
        for tool_name in ("discord", "discord_admin"):
            props = registry._tools[tool_name].schema["parameters"]["properties"]
            assert props["applied_tags"]["type"] == "array"
            assert props["applied_tags"]["items"] == {"type": "string"}
            assert props["content"]["type"] == "string"


# ---------------------------------------------------------------------------
# Toolset: discord / discord_admin only in hermes-discord
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Capability detection (privileged intents)
# ---------------------------------------------------------------------------

class TestCapabilityDetection:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_both_intents_enabled(self, mock_req):
        # flags: GUILD_MEMBERS (1<<14) + MESSAGE_CONTENT (1<<18) = 278528
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        caps = _fetch_capabilities("tok")
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True
        assert caps["detected"] is True


    @patch("tools.discord_tool._discord_request")
    def test_detection_failure_is_permissive(self, mock_req):
        """If detection fails (network/401/revoked token), expose everything
        and let runtime errors surface. Silent failure should never hide
        actions the bot actually has."""
        mock_req.side_effect = DiscordAPIError(401, "unauthorized")
        caps = _fetch_capabilities("tok")
        assert caps["detected"] is False
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True


class TestNonBlockingCapabilityDetection:
    """The schema-build path must never block on a discord.com HTTP call.

    ``_detect_capabilities_nonblocking`` resolves memory cache → disk cache →
    permissive default (+ background detect), keeping the ~2s blocking
    detection off the first-token critical path (TTFT fix, July 2026).
    """

    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    def test_memory_cache_hit_no_network(self):
        from tools.discord_tool import _capability_cache, _detect_capabilities_nonblocking
        caps_in = {"has_members_intent": False, "has_message_content": True, "detected": True}
        _capability_cache["tok"] = caps_in
        with patch("tools.discord_tool._discord_request") as mock_req:
            caps = _detect_capabilities_nonblocking("tok")
        assert caps == caps_in
        mock_req.assert_not_called()


    def test_disk_cache_expires(self, tmp_path, monkeypatch):
        import time as _time

        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        caps_in = {"has_members_intent": True, "has_message_content": True, "detected": True}
        dt._save_caps_to_disk("tok", caps_in)
        # Rewrite timestamp to be stale
        import json as _json
        p = tmp_path / "discord_capabilities.json"
        data = _json.loads(p.read_text())
        for entry in data.values():
            entry["ts"] = _time.time() - dt._CAPABILITY_DISK_TTL_SECONDS - 10
        p.write_text(_json.dumps(data))
        assert dt._load_caps_from_disk("tok") is None

    def test_cache_is_keyed_by_token(self, tmp_path, monkeypatch):
        """Regression: token A's capabilities must not leak to token B.

        A single global cache once served the first token's capabilities to every
        later token, producing wrong schema gating for rotated or multi-token
        deployments. Both the memory cache and the disk cache are per-token.
        """
        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        dt._save_caps_to_disk(
            "tok_a", {"has_members_intent": True, "has_message_content": True, "detected": True})
        dt._save_caps_to_disk(
            "tok_b", {"has_members_intent": False, "has_message_content": False, "detected": True})

        with patch("tools.discord_tool._discord_request") as mock_req, \
             patch("tools.discord_tool.threading.Thread") as mock_thread:
            caps_a = dt._detect_capabilities_nonblocking("tok_a")
            caps_b = dt._detect_capabilities_nonblocking("tok_b")
            assert caps_a["has_members_intent"] is True
            assert caps_a["has_message_content"] is True
            assert caps_b["has_members_intent"] is False
            assert caps_b["has_message_content"] is False

            # Repeat calls are served from each token's own memory entry, not disk.
            monkeypatch.setattr(dt, "_load_caps_from_disk", lambda _token: None)
            assert dt._detect_capabilities_nonblocking("tok_a") == caps_a
            assert dt._detect_capabilities_nonblocking("tok_b") == caps_b
        mock_req.assert_not_called()
        mock_thread.assert_not_called()

    def test_schema_build_uses_nonblocking_path(self, monkeypatch):
        """get_dynamic_schema_core must not call the blocking detection."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        with patch("tools.discord_tool._load_caps_from_disk", return_value=None), \
             patch("tools.discord_tool.threading.Thread") as mock_thread, \
             patch("tools.discord_tool._discord_request") as mock_req:
            schema = get_dynamic_schema_core()
        # No blocking HTTP call happened on the schema-build path
        mock_req.assert_not_called()
        # Background detection was scheduled exactly once
        assert mock_thread.call_count == 1
        assert schema is not None
        actions = set(schema["parameters"]["properties"]["action"]["enum"])
        assert actions == set(_CORE_ACTIONS.keys())  # permissive default


# ---------------------------------------------------------------------------
# Config allowlist
# ---------------------------------------------------------------------------

class TestConfigAllowlist:
    @pytest.fixture(autouse=True)
    def _reset_tools_logger(self):
        """Restore the ``tools`` logger level after cross-test pollution.

        ``AIAgent(quiet_mode=True)`` globally sets ``tools`` and
        ``tools.*`` children to ``ERROR`` (see run_agent.py quiet_mode
        block).  A persistent test process keeps that setting, so a
        streaming test will silence WARNING-level logs from
        ``tools.discord_tool`` for every test that follows.  Reset here so
        ``caplog`` can capture warnings regardless of earlier tests.
        """
        import logging as _logging
        _prev_tools = _logging.getLogger("tools").level
        _prev_dt = _logging.getLogger("tools.discord_tool").level
        _logging.getLogger("tools").setLevel(_logging.NOTSET)
        _logging.getLogger("tools.discord_tool").setLevel(_logging.NOTSET)
        try:
            yield
        finally:
            _logging.getLogger("tools").setLevel(_prev_tools)
            _logging.getLogger("tools.discord_tool").setLevel(_prev_dt)

    def test_empty_string_returns_none(self, monkeypatch):
        """Empty config means no allowlist — all actions visible."""
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        assert _load_allowed_actions_config() is None

    def test_comma_separated_string(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels,fetch_messages"}},
        )
        result = _load_allowed_actions_config()
        assert result == ["list_guilds", "list_channels", "fetch_messages"]


    def test_config_load_failure_is_permissive(self, monkeypatch):
        """If config can't be loaded at all, fall back to None (all allowed)."""
        def bad_load():
            raise RuntimeError("disk gone")
        monkeypatch.setattr("hermes_cli.config.load_config", bad_load)
        assert _load_allowed_actions_config() is None


# ---------------------------------------------------------------------------
# Action filtering combines intents + allowlist
# ---------------------------------------------------------------------------

class TestAvailableActions:
    def test_all_available_when_unrestricted(self):
        caps = {"detected": True, "has_members_intent": True, "has_message_content": True}
        assert _available_actions(caps, None) == list(_ACTIONS.keys())

    def test_no_members_intent_hides_member_actions(self):
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        actions = _available_actions(caps, None)
        assert "search_members" not in actions
        assert "member_info" not in actions
        # fetch_messages stays — MESSAGE_CONTENT affects content field but action works
        assert "fetch_messages" in actions

    def test_allowlist_intersects_with_intents(self):
        """Allowlist can only narrow — not re-enable intent-gated actions."""
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        allowlist = ["list_guilds", "search_members", "fetch_messages"]
        actions = _available_actions(caps, allowlist)
        # search_members gated by intent → stripped even though allowlisted;
        # result stays in canonical order regardless of allowlist order
        assert actions == ["list_guilds", "fetch_messages"]


# ---------------------------------------------------------------------------
# Dynamic schema build (integration of intents + config)
# ---------------------------------------------------------------------------

class TestDynamicSchema:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_no_token_returns_none(self, mock_req, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None
        mock_req.assert_not_called()


    @patch("tools.discord_tool._discord_request")
    def test_no_members_intent_hides_search_members_from_core(
        self, mock_req, monkeypatch,
    ):
        """search_members is a core action gated by GUILD_MEMBERS intent."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.return_value = {"flags": 1 << 18}  # only MESSAGE_CONTENT
        # Warm the capability cache — schema builds are non-blocking and use
        # the permissive default until detection has completed (background
        # thread + disk cache); filtering applies once caps are known.
        import tools.discord_tool as dt
        dt._capability_cache["tok"] = _fetch_capabilities("tok")
        schema = get_dynamic_schema_core()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert "search_members" not in actions

    @patch("tools.discord_tool._discord_request")
    def test_config_allowlist_narrows_admin_schema(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        schema = get_dynamic_schema_admin()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "list_channels"]

    @patch("tools.discord_tool._discord_request")
    def test_empty_allowlist_with_valid_values_hides_tools(self, mock_req, monkeypatch):
        """If the allowlist resolves to zero valid actions (e.g. all names
        were typos), get_dynamic_schema returns None so the tool is dropped."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "typo_one,typo_two"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None


# ---------------------------------------------------------------------------
# Runtime allowlist enforcement (defense in depth — schema already filtered)
# ---------------------------------------------------------------------------

class TestRuntimeAllowlistEnforcement:
    @patch("tools.discord_tool._discord_request")
    def test_denied_action_blocked_at_runtime(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        result = json.loads(discord_admin_handler(action="add_role", guild_id="1", user_id="2", role_id="3"))
        assert "error" in result
        assert "disabled by config" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_allowed_action_proceeds(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        mock_req.return_value = []
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "guilds" in result


# ---------------------------------------------------------------------------
# 403 enrichment
# ---------------------------------------------------------------------------

class Test403Enrichment:
    @patch("tools.discord_tool._discord_request")
    def test_403_in_runtime_is_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(403, '{"message":"Missing Permissions"}')
        result = json.loads(discord_admin_handler(
            action="add_role", guild_id="1", user_id="2", role_id="3",
        ))
        assert "error" in result
        assert "MANAGE_ROLES" in result["error"]
        assert "Missing Permissions" in result["error"]  # Raw body preserved

    @patch("tools.discord_tool._discord_request")
    def test_non_403_errors_are_not_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(500, "server error")
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "500" in result["error"]
        assert "MANAGE_ROLES" not in result["error"]


# ---------------------------------------------------------------------------
# model_tools integration — dynamic schema replaces static
# ---------------------------------------------------------------------------

class TestModelToolsIntegration:
    def setup_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    def teardown_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    @patch("tools.discord_tool._discord_request")
    def test_discord_admin_schema_rebuilt_by_get_tool_definitions(
        self, mock_req, monkeypatch,
    ):
        """When tools.schemas.get_tool_definitions runs with discord_admin
        available, it should replace the static schema with the dynamic one."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,server_info"}},
        )
        # Bot without GUILD_MEMBERS intent
        mock_req.return_value = {"flags": 0}

        from tools.schemas import get_tool_definitions
        # skip_tool_search_assembly: this test exercises the dynamic schema
        # rebuild; under tiered disclosure the discord tools defer behind the
        # bridge, but the rebuilt schema is what tool_describe serves.
        tools = get_tool_definitions(enabled_toolsets=["hermes-discord"], quiet_mode=True,
                                     skip_tool_search_assembly=True)
        discord_admin_tool = next(
            (t for t in tools if t.get("function", {}).get("name") == "discord_admin"),
            None,
        )
        assert discord_admin_tool is not None, "discord_admin should be in the schema"
        actions = discord_admin_tool["function"]["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "server_info"]


# ---------------------------------------------------------------------------
# Snowflake ID validation
# ---------------------------------------------------------------------------

class TestSnowflakeValidation:
    """Regression tests for Discord snowflake ID validation (issue #36652)."""

    def test_valid_snowflake_accepted(self):
        """Numeric strings of 1-20 digits should pass validation."""
        from tools.discord_tool import _validate_snowflake
        # Should not raise
        _validate_snowflake("123456789012345678", "channel_id")
        _validate_snowflake("1", "id")
        _validate_snowflake("99999999999999999999", "id")  # 20 digits

    def test_empty_string_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("", "channel_id")

    def test_slash_in_id_rejected(self):
        """IDs containing '/' could cause path traversal."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123/456", "channel_id")

    def test_question_mark_rejected(self):
        """IDs containing '?' could inject query parameters."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord guild_id"):
            _validate_snowflake("123?evil=true", "guild_id")

    def test_letters_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord message_id"):
            _validate_snowflake("abc123", "message_id")

    def test_fullwidth_unicode_digits_rejected(self):
        """Unicode decimal digits match ``\\d`` in Python but are not ASCII snowflakes."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("１２３", "channel_id")

    def test_trailing_newline_rejected(self):
        """``$`` matches before a final newline; validation must anchor the whole string."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123\n", "channel_id")

    def test_too_long_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord user_id"):
            _validate_snowflake("1" * 21, "user_id")  # 21 digits

    @patch("tools.discord_tool._discord_request")
    def test_invalid_guild_id_returns_error(self, mock_req, monkeypatch):
        """Invalid IDs should return a JSON error, not crash."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="../../etc")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_channel_id_in_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_core(action="fetch_messages", channel_id="bad?id=1")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord channel_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_message_id_in_delete(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(
            action="delete_message", channel_id="123456789", message_id="../secret")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord message_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_fullwidth_digit_guild_id_returns_error_without_request(self, mock_req, monkeypatch):
        """A full-width digit guild_id must fail validation before any HTTP call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="１２３４５")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_ids_pass_through(self, mock_req, monkeypatch):
        """Valid snowflake IDs should reach the API call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "123456789", "name": "test", "type": 0}
        result = discord_admin_handler(action="channel_info", channel_id="123456789")
        data = json.loads(result)
        assert "error" not in data
        mock_req.assert_called_once()

    @pytest.mark.parametrize("action, kwargs, field", [
        ("create_thread", {"name": "t", "message_id": "1/../2"}, "message_id"),
        ("fetch_messages", {"before": "1?x=y"}, "before"),
        ("fetch_messages", {"after": "１２３"}, "after"),
    ])
    @patch("tools.discord_tool._discord_request")
    def test_invalid_optional_id_returns_error_without_request(
            self, mock_req, monkeypatch, action, kwargs, field):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        data = json.loads(discord_core(action=action, channel_id="11", **kwargs))
        assert f"Invalid Discord {field}" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_pagination_ids_reach_request(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = []
        data = json.loads(discord_core(
            action="fetch_messages", channel_id="11", before="1001", after="999"))
        assert "error" not in data
        assert mock_req.call_args.kwargs["params"] == {"limit": "50", "before": "1001", "after": "999"}
