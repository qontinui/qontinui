"""What the browser lists that is no tab, and the settings that name a tab."""

from typing import Any

import pytest

from qontinui.config.models.targets import AccessibilityTarget
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.accessibility.cdp_pages import (
    UnclearTabError,
    choose_tab,
    shown,
)


def listed(address: str, kind: str = "page") -> dict[str, Any]:
    return {"id": address, "type": kind, "url": address}


SHOP, BANK = listed("https://shop.test/"), listed("https://bank.test/?from=shop.test")
# As Chrome 161 and 148 list them
OTHERS = [
    listed("devtools://devtools/bundled/devtools_app.html?targetType=tab"),
    listed("chrome-extension://admccjkmockfdflocgggjfgdacdodkdf/options.html"),
    listed("chrome-extension://admccjkmockfdflocgggjfgdacdodkdf/sw.js", "service_worker"),
    listed("chrome://tab-search.top-chrome/", "browser_ui"),
    listed("chrome://tab-search.top-chrome/"),
    listed("edge://tab-search.top-chrome/"),
    listed("https://shop.test/frame", "iframe"),
]


def test_what_is_no_tab_does_not_count():
    assert choose_tab([*OTHERS, SHOP], None) is SHOP
    assert choose_tab([*OTHERS, SHOP], 0) is SHOP
    with pytest.raises(UnclearTabError, match="the text in cdpPageUrl") as error:
        choose_tab([*OTHERS, SHOP], "chrome")
    assert str(error.value).endswith("Open tabs:\n  https://shop.test/")
    assert choose_tab(OTHERS, None) is None


def test_a_page_of_the_browser_can_be_a_tab():
    settings = listed("chrome://settings/")
    assert choose_tab([settings], None) is settings


@pytest.mark.parametrize(
    "address, expected",
    [
        ("https://shop.test/reset", "https://shop.test/reset"),
        ("https://shop.test/reset?token=s3cret#s3cret", "https://shop.test/reset?…"),
        ("https://shop.test/#token=s3cret?s3cret", "https://shop.test/#…"),
        ("https://shop.test/?", "https://shop.test/?"),
        ("https://ann:s3cret@shop.test/@ann", "https://shop.test/@ann"),
        ("https://ann:s3@cret@shop.test", "https://shop.test"),
        ("https://ann:s3/cret@shop.test/a", "https://shop.test/a"),
        ("https://ann:s3?cret@shop.test/a", "https://shop.test/a"),
        ("https://ann:s3#c;ret@shop.test/a", "https://shop.test/a"),
        ("http://shop.test:8080/@ann", "http://shop.test:8080/@ann"),
        ("http://[::1]:8080/@ann", "http://[::1]:8080/@ann"),
        ("https://shop.test/a;jsessionid=s3cret?b", "https://shop.test/a;…"),
        ("view-source:https://ann:s3cret@shop.test/", "view-source:https://shop.test/"),
        ("shop.test/@ann", "shop.test/@ann"),
        ("data:text/html," + "x" * 500, "data:text/html," + "x" * 105 + "…"),
    ],
)
def test_an_address_is_shown_without_secrets(address: str, expected: str):
    assert shown(address) == expected


def refusal(tabs: list[str], wanted: str | None) -> str:
    with pytest.raises(UnclearTabError) as error:
        choose_tab([listed(address) for address in tabs], wanted)
    return str(error.value)


def test_many_tabs_are_not_all_listed_but_those_that_match_are():
    others = [f"https://shop.test/{i}" for i in range(30)]
    message = refusal([*others, "https://bank.test/a", "https://bank.test/b"], "bank.test")
    lines = message.splitlines()
    assert lines[1:3] == ["  https://bank.test/a", "  https://bank.test/b"]
    assert len(lines) == 22 and lines[-1] == "  and 12 more"


@pytest.mark.parametrize(
    "tabs, why",
    [
        (["https://a.test/?1", "https://a.test/?2"], "after the ?, # or ;"),
        (["https://a.test/;1", "https://a.test/;2"], "after the ?, # or ;"),
        (["https://a.test/#1", "https://a.test/#2"], "after the ?, # or ;"),
        (["https://a:b@a.test/", "https://a.test/"], "in what is left out here"),
        (["data:," + "x" * 200, "data:," + "x" * 201], "in what is left out here"),
        (["https://a.test/", "https://a.test/"], None),
        (["https://a.test/?1", "https://a.test/#1"], None),
    ],
)
def test_the_message_says_why_tabs_look_the_same(tabs: list[str], why: str | None):
    message = refusal(tabs, None)
    if why is None:
        assert "look the same" not in message
    else:
        assert f"look the same, as they differ only {why}." in message


def test_what_is_not_shown_still_counts():
    tabs = [listed("https://a.test/?tab=1"), listed("https://a.test/?tab=2")]
    assert choose_tab(tabs, "?tab=2") is tabs[1]


@pytest.mark.parametrize("wanted", [OTHERS[1]["url"], "chrome-extension://admc"])
def test_a_page_of_an_extension_is_a_tab_when_it_is_named(wanted: str):
    assert choose_tab([*OTHERS, SHOP], wanted) is OTHERS[1]


def test_a_known_tab_may_show_a_page_of_an_extension():
    assert choose_tab([*OTHERS, SHOP], "/shop", known_id=OTHERS[1]["id"]) is OTHERS[1]


def test_neither_the_settings_nor_a_target_print_a_secret():
    page = "token=s3cret"
    assert "s3cret" not in repr(HALConfig(accessibility_cdp_page_url=page))
    assert "s3cret" not in repr(AccessibilityTarget(name="a", cdpPageUrl=page))
    with pytest.raises(ValueError, match="needs a ref") as error:
        AccessibilityTarget.model_validate({"cdpPageUrl": page})
    assert "s3cret" not in str(error.value)


def test_an_index_is_exact():
    assert choose_tab([SHOP, BANK], 1, known_id=SHOP["id"]) is BANK
    for index in (-1, 2):
        with pytest.raises(UnclearTabError, match=f"with the index {index}"):
            choose_tab([SHOP, BANK], index)


def test_the_environment_can_name_the_tab(monkeypatch: pytest.MonkeyPatch):
    name = "QONTINUI_ACCESSIBILITY_CDP_PAGE_URL"
    for value, expected in ((None, None), ("", None), ("/shop", "/shop")):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
        config = HALConfig()
        assert config.accessibility_cdp_page_url == expected
        assert HALConfig.from_dict(config.to_dict()) == config
