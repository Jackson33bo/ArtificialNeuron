package io.github.jackson33bo.artificialneuron

import android.os.Bundle
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.chaquo.python.PyException
import com.chaquo.python.Python
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors

/** Thin UI over `neuron_bridge.Session`; all neuron logic runs in Python. */
class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        onClick(R.id.process) { listOf("process", text(R.id.input)) }
        onClick(R.id.resetMemory) { listOf("reset_memory") }
        onClick(R.id.resetAll) { listOf("reset_all") }
        onClick(R.id.train) {
            val sequence = findViewById<CheckBox>(R.id.sequence).isChecked
            listOf("train", text(R.id.examples), text(R.id.epochs), sequence)
        }
        onClick(R.id.apply) {
            listOf("configure", text(R.id.inputSize), text(R.id.alpha), text(R.id.rate))
        }
        findViewById<EditText>(R.id.input).setOnEditorActionListener { _, action, event ->
            // Enter on a physical keyboard or "Done" on the on-screen one.
            val enter = action == EditorInfo.IME_ACTION_DONE || event?.action == 0
            if (enter) findViewById<Button>(R.id.process).performClick()
            true
        }
        run(listOf("state"))
    }

    private fun text(id: Int) = findViewById<EditText>(id).text.toString()

    /** [request] is evaluated on the UI thread: method name followed by its arguments. */
    private fun onClick(id: Int, request: () -> List<Any>) {
        findViewById<Button>(id).setOnClickListener { run(request()) }
    }

    /** Calls Python on one background thread, then renders the returned state. */
    private fun run(request: List<Any>) {
        setBusy(true)
        worker.execute {
            val result = runCatching {
                val session = Python.getInstance().getModule("neuron_bridge").callAttr("get_session")
                val arguments = request.drop(1).toTypedArray()
                JSONObject(session.callAttr(request[0] as String, *arguments).toString())
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                setBusy(false)
                result.onSuccess(::render).onFailure(::showError)
            }
        }
    }

    private fun setBusy(busy: Boolean) {
        listOf(R.id.process, R.id.resetMemory, R.id.resetAll, R.id.train, R.id.apply)
            .forEach { findViewById<Button>(it).isEnabled = !busy }
    }

    private fun showError(error: Throwable) {
        val message = if (error is PyException) {
            error.message.orEmpty().substringAfter(": ")
        } else {
            error.toString()
        }
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    private fun render(state: JSONObject) {
        val output = if (state.isNull("output")) "—" else "%.4f".format(Locale.US, state.getDouble("output"))
        set(R.id.output, "Salida: $output")
        set(
            R.id.config,
            "${state.getInt("inputSize")} entrada(s) · alpha ${state.getDouble("alpha")} · " +
                "tasa ${state.getDouble("learningRate")}",
        )
        findViewById<BarsView>(R.id.memoryBars).values = state.getJSONArray("memory").doubles()

        val weights = state.getJSONArray("weights").doubles()
        val memoryWeights = state.getJSONArray("memoryWeights").doubles()
        val rows = weights.indices.joinToString("\n") {
            "x${it + 1}: %+.3f    m${it + 1}: %+.3f".format(Locale.US, weights[it], memoryWeights[it])
        }
        set(R.id.weights, rows + "\nsesgo: %+.3f".format(Locale.US, state.getDouble("bias")))

        val history = state.getJSONArray("history")
        set(
            R.id.history,
            if (history.length() == 0) "Sin experimentos todavía."
            else (0 until history.length()).joinToString("\n") { history.getString(it) },
        )

        val curve = findViewById<CurveView>(R.id.curve)
        val training = state.optJSONObject("training")
        if (training != null) {
            val predictions = training.getJSONArray("predictions")
            set(
                R.id.trainResult,
                "Error %.4f → %.4f\n".format(Locale.US, training.getDouble("before"), training.getDouble("after")) +
                    (0 until predictions.length()).joinToString("\n") { predictions.getString(it) },
            )
            curve.values = training.getJSONArray("curve").doubles()
        } else {
            set(R.id.trainResult, "")
            curve.values = emptyList()
        }
    }

    private fun set(id: Int, value: String) {
        findViewById<TextView>(id).text = value
    }

    private fun JSONArray.doubles() = (0 until length()).map { getDouble(it) }

    private companion object {
        // Shared by all activity instances so Python calls never overlap.
        val worker = Executors.newSingleThreadExecutor()
    }
}
