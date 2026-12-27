package io.github.jackson33bo.artificialneuron

import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** Drives the real UI on a device, so the Python engine runs inside Android. */
@RunWith(AndroidJUnit4::class)
class MainActivityTest {
    private lateinit var scenario: ActivityScenario<MainActivity>

    @Before
    fun start() {
        scenario = ActivityScenario.launch(MainActivity::class.java)
        click(R.id.resetAll)
        await(R.id.history) { it == "Sin experimentos todavía." }
    }

    @After
    fun stop() = scenario.close()

    @Test
    fun processingUpdatesMemoryOutputAndHistory() {
        type(R.id.input, "1, 0")
        click(R.id.process)
        await(R.id.history) { it.contains("Entrada [1, 0]") }
        assertTrue(memory().contentEquals(doubleArrayOf(0.5, 0.0)))

        click(R.id.resetMemory)
        await(R.id.history) { it.contains("Memoria reiniciada") }
        assertTrue(memory().contentEquals(doubleArrayOf(0.0, 0.0)))
    }

    @Test
    fun trainingLearnsAndSurvivesRecreation() {
        click(R.id.train)
        await(R.id.trainResult) { it.startsWith("Error") }
        await(R.id.history) { it.contains("Entrenamiento: 500") }
        val weights = read(R.id.weights)
        assertTrue(!weights.contains("x1: +0.000"))
        val result = read(R.id.trainResult)

        scenario.recreate()
        await(R.id.history) { it.contains("Entrenamiento: 500") }
        assertEquals(weights, read(R.id.weights))
        assertEquals(result, read(R.id.trainResult))
    }

    @Test
    fun invalidInputKeepsState() {
        type(R.id.input, "hola")
        click(R.id.process)
        Thread.sleep(1500)
        assertEquals("Sin experimentos todavía.", read(R.id.history))
    }

    private fun click(id: Int) {
        val deadline = System.currentTimeMillis() + 60_000
        var clicked = false
        while (!clicked) {
            scenario.onActivity {
                val button = it.findViewById<Button>(id)
                if (button.isEnabled) clicked = button.performClick()
            }
            check(System.currentTimeMillis() < deadline) { "Button stayed disabled" }
            if (!clicked) Thread.sleep(100)
        }
    }

    private fun type(id: Int, value: String) =
        scenario.onActivity { it.findViewById<EditText>(id).setText(value) }

    private fun read(id: Int): String {
        var value = ""
        scenario.onActivity { value = it.findViewById<TextView>(id).text.toString() }
        return value
    }

    private fun memory(): DoubleArray {
        var values = DoubleArray(0)
        scenario.onActivity {
            values = it.findViewById<BarsView>(R.id.memoryBars).values.toDoubleArray()
        }
        return values
    }

    private fun await(id: Int, condition: (String) -> Boolean) {
        val deadline = System.currentTimeMillis() + 60_000
        while (!condition(read(id))) {
            check(System.currentTimeMillis() < deadline) { "Timed out, text was: ${read(id)}" }
            Thread.sleep(100)
        }
    }
}
