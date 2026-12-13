package li.joye.yakuyomi.engine

import java.lang.reflect.Modifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

@OptIn(EngineRuntimeDiagnosticsApi::class, NcnnLoadDiagnosticApi::class)
class RuntimeModelDiagnosticsTest {
    @Test fun closedHandleDoesNotInitializeOrInspectANativeNet() {
        val result = observeRuntimeNet(0L)
        assertEquals(RuntimeNetState.CLOSED, result.state)
        assertNull(result.options)
    }

    @Test fun detectorThreadRequestUsesDefaultForNonpositiveValuesAndRetainsPositiveRequests() {
        for (configured in listOf(-1, Int.MIN_VALUE, 0)) {
            assertEquals(0, detectorRuntimeThreadRequest(NcnnFlavor(numThreads = configured)))
        }
        for (configured in listOf(1, 4, 17, Int.MAX_VALUE)) {
            assertEquals(configured, detectorRuntimeThreadRequest(NcnnFlavor(numThreads = configured)))
        }
    }

    @Test fun detectorProjectionHasNoModelPathOrFlavorHookAndPreservesRawFloatBits() {
        val config = DetectorConfig(minSide = -0.0f, dbBoxThreshold = Float.fromBits(0x7fc04321))
        val value = config.configurationDiagnostics()
        assertEquals(Int.MIN_VALUE, value.minSideBits)
        assertEquals(0x7fc04321, value.dbBoxThresholdBits)
        for (type in listOf(DetectorRuntimeSnapshot::class.java, DetectorConfigurationSnapshot::class.java,
            RuntimeNetSnapshot::class.java, RuntimeNetOptions::class.java)) {
            assertFalse(type.simpleName, type.declaredFields
                .filterNot { Modifier.isStatic(it.modifiers) || it.isSynthetic }
                .any { it.type == String::class.java || it.type == NcnnFlavor::class.java })
        }
    }

    @Test fun everyActualOptionFieldIsCopiedWithItsOwnValue() {
        val constructor = NcnnNetOptions::class.java.declaredConstructors.single { it.parameterCount == 22 }
        for (oneHot in 2 until constructor.parameterCount) {
            val arguments = Array<Any>(constructor.parameterCount) { index ->
                when (index) {
                    0 -> 3
                    1 -> 71
                    else -> index == oneHot
                }
            }
            val actual = constructor.newInstance(*arguments) as NcnnNetOptions
            val projected = actual.runtimeOptionsSnapshot()
            fun values(instance: Any): Map<String, Any?> = instance.javaClass.declaredFields
                .filterNot { Modifier.isStatic(it.modifiers) || it.isSynthetic }
                .associate { it.isAccessible = true; it.name to it.get(instance) }
            assertEquals(values(actual), values(projected))
        }
    }
}
