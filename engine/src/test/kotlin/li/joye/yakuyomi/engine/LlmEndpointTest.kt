package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class LlmEndpointTest {
    @Test fun gatewayPathNamesDoNotSelectTheChatOperation() {
        val custom = LlmProviders.byId("custom")
        for (base in listOf("/chat/completions-proxy", "/chat/completions-proxy/v1", "/chat/completions/team/v1")) {
            val root = "https://local.invalid" + base.removeSuffix("/v1") + "/v1"
            val address = "https://local.invalid$base?view=a%2Fb"
            assertEquals("$root/models?view=a%2Fb", LlmProviders.modelsUrlOf(custom, address))
            assertEquals("$root/chat/completions?view=a%2Fb", LlmProviders.chatUrlOf(custom, address))
            assertEquals("$root/models", LlmProviders.modelsUrlOf(custom, "$root/chat/completions?view=a%2Fb"))
        }
    }

    @Test fun existingChatSubrouteKeepsItsQueryAndDiscoveryRoot() {
        val custom = LlmProviders.byId("custom")
        val address = "https://local.invalid/team/v1/chat/completions/stream?view=x"
        assertEquals(address, LlmProviders.chatUrlOf(custom, address))
        assertEquals("https://local.invalid/team/v1/models", LlmProviders.modelsUrlOf(custom, address))
    }

    @Test fun baseOptionsApplyToBothRoutesAndPathLikeQueryValuesDoNotSelectARoute() {
        val custom = LlmProviders.byId("custom")
        val query = "route=/chat/completions&tag=a%2Fb&tag=c"
        val base = "https://[::1]:8443/team%2Fblue/v1/?$query#only-on-device"
        assertEquals("https://[::1]:8443/team%2Fblue/v1/models?$query", LlmProviders.modelsUrlOf(custom, base))
        assertEquals("https://[::1]:8443/team%2Fblue/v1/chat/completions?$query", LlmProviders.chatUrlOf(custom, base))
    }

    @Test fun fullChatOptionsStayOnChatAndTheFragmentIsOmitted() {
        val custom = LlmProviders.byId("custom")
        for (path in listOf("/v1/chat/completions", "/v1/completions")) {
            val base = "http://local.invalid$path?view=x%2Fy#mobile"
            assertEquals("http://local.invalid$path?view=x%2Fy", LlmProviders.chatUrlOf(custom, base))
            assertEquals("http://local.invalid/v1/models", LlmProviders.modelsUrlOf(custom, base))
        }
    }

    @Test fun invalidAddressesHaveNoEndpointAndV1MayBeTheHostName() {
        val custom = LlmProviders.byId("custom")
        for (base in listOf("", "not a URL", "ftp://local.invalid/models")) {
            assertEquals("", LlmProviders.modelsUrlOf(custom, base))
            assertEquals("", LlmProviders.chatUrlOf(custom, base))
        }
        assertEquals("http://v1/v1/models", LlmProviders.modelsUrlOf(custom, "http://v1#mobile"))
        assertEquals("http://v1/v1/chat/completions", LlmProviders.chatUrlOf(custom, "http://v1#mobile"))
    }

    @Test fun modelListAddressKeepsTheOriginAndEncodedPrefix() {
        for (provider in listOf("custom", "sakura").map(LlmProviders::byId)) {
            val base = "https://[::1]:8443/team%2Fblue/v2/models/?view=a%2Fb#section"
            assertEquals("https://[::1]:8443/team%2Fblue/v2/models?view=a%2Fb", LlmProviders.modelsUrlOf(provider, base))
            assertEquals("https://[::1]:8443/team%2Fblue/v2/chat/completions", LlmProviders.chatUrlOf(provider, base))
        }
    }

    @Test fun aHostNamedModelsIsAnOriginAndBuiltinProvidersKeepTheirOwnEndpoints() {
        val custom = LlmProviders.byId("custom")
        assertEquals("http://models/v1/models", LlmProviders.modelsUrlOf(custom, "http://models"))
        assertEquals("http://models/v1/chat/completions", LlmProviders.chatUrlOf(custom, "http://models"))
        val builtin = LlmProviders.byId("openai")
        assertEquals(builtin.modelsUrl, LlmProviders.modelsUrlOf(builtin, "https://local.invalid/models"))
        assertEquals(builtin.chatUrl, LlmProviders.chatUrlOf(builtin, "https://local.invalid/models"))
    }

    @Test fun bareVersionAndExistingFullChatAddressesResolveAsBefore() {
        val custom = LlmProviders.byId("custom")
        assertEquals(
            "https://local.invalid/team/models",
            LlmProviders.modelsUrlOf(custom, "https://local.invalid/team/models/chat/completions"),
        )
        for (input in listOf("http://127.0.0.1", "http://127.0.0.1/v1/", "http://127.0.0.1/v1/chat/completions")) {
            assertEquals("http://127.0.0.1/v1/models", LlmProviders.modelsUrlOf(custom, input))
            assertEquals("http://127.0.0.1/v1/chat/completions", LlmProviders.chatUrlOf(custom, input))
        }
    }

    @Test fun versionedNonV1FullChatAddressesKeepTheirApiRootForModelDiscovery() {
        val custom = LlmProviders.byId("custom")
        val cases = mapOf(
            "https://example.invalid/v2/chat/completions" to "https://example.invalid/v2/models",
            "https://open.bigmodel.invalid/api/paas/v4/chat/completions?foo=1" to "https://open.bigmodel.invalid/api/paas/v4/models",
            "https://generativelanguage.invalid/v1beta/openai/chat/completions" to "https://generativelanguage.invalid/v1beta/openai/models",
            "https://api.deepseek.invalid/chat/completions" to "https://api.deepseek.invalid/v1/models",
        )
        for ((chatInput, expectedModels) in cases) {
            assertEquals(chatInput, LlmProviders.chatUrlOf(custom, chatInput))
            assertEquals(expectedModels, LlmProviders.modelsUrlOf(custom, chatInput))
        }
    }
}
