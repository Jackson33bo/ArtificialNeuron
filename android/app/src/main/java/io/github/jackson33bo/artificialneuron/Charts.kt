package io.github.jackson33bo.artificialneuron

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.google.android.material.color.MaterialColors
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

private fun View.dp(value: Float) = value * resources.displayMetrics.density

private fun View.paint(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).also {
    it.color = MaterialColors.getColor(this, color)
    it.textSize = dp(13f)
    it.strokeWidth = dp(2f)
}

/** One horizontal bar per memory channel, drawn from a central zero line. */
class BarsView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private val bar = paint(androidx.appcompat.R.attr.colorPrimary)
    private val label = paint(com.google.android.material.R.attr.colorOnSurface)

    var values: List<Double> = emptyList()
        set(value) {
            field = value
            contentDescription = value.joinToString(prefix = "Memoria: ") { "%.3f".format(Locale.US, it) }
            requestLayout()
            invalidate()
        }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val height = (dp(28f) * max(1, values.size)).toInt()
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), height)
    }

    override fun onDraw(canvas: Canvas) {
        val scale = max(1.0, values.maxOfOrNull { abs(it) } ?: 1.0)
        val left = dp(90f)
        val zero = (left + width) / 2
        val half = (width - left) / 2
        values.forEachIndexed { index, value ->
            val top = index * dp(28f) + dp(4f)
            canvas.drawText("m${index + 1} %.3f".format(Locale.US, value), 0f, top + dp(15f), label)
            val end = zero + (value / scale * half).toFloat()
            canvas.drawRect(minOf(zero, end), top, maxOf(zero, end), top + dp(20f), bar)
        }
        canvas.drawLine(zero, 0f, zero, height.toFloat(), label)
    }
}

/** Training error per epoch. */
class CurveView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private val line = paint(androidx.appcompat.R.attr.colorPrimary)

    var values: List<Double> = emptyList()
        set(value) {
            field = value
            visibility = if (value.size > 1) VISIBLE else GONE
            invalidate()
        }

    init {
        visibility = GONE
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), dp(100f).toInt())
    }

    override fun onDraw(canvas: Canvas) {
        if (values.size < 2) return
        val top = max(values.max(), 1e-9)
        val step = width.toFloat() / (values.size - 1)
        fun y(value: Double) = (dp(4f) + (1 - value / top) * (height - dp(8f))).toFloat()
        for (i in 1 until values.size) {
            canvas.drawLine((i - 1) * step, y(values[i - 1]), i * step, y(values[i]), line)
        }
    }
}
