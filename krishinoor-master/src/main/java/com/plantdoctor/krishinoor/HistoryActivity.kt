package com.plantdoctor.krishinoor

import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.cardview.widget.CardView
import com.plantdoctor.krishinoor.databinding.ActivityHistoryBinding
import org.json.JSONArray
import org.json.JSONObject

class HistoryActivity : AppCompatActivity() {

    private lateinit var binding: ActivityHistoryBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityHistoryBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.backBtn.setOnClickListener { finish() }

        loadAndDisplayHistory()
    }

    private fun loadAndDisplayHistory() {
        val prefs = getSharedPreferences("plant_doctor", MODE_PRIVATE)

        // Load all scans from JSON array stored in SharedPreferences
        // This is the new multi-scan storage format
        val jsonArrayStr = prefs.getString("scan_history_array", null)

        if (jsonArrayStr == null) {
            // No scans at all — show empty state
            binding.emptyState.visibility = View.VISIBLE
            binding.historyContent.visibility = View.GONE
            return
        }

        val scanArray = JSONArray(jsonArrayStr)

        if (scanArray.length() == 0) {
            binding.emptyState.visibility = View.VISIBLE
            binding.historyContent.visibility = View.GONE
            return
        }

        // We have scans — show the list
        binding.emptyState.visibility = View.GONE
        binding.historyContent.visibility = View.VISIBLE

        // Clear any existing views (in case of refresh)
        binding.historyContent.removeAllViews()

        // Loop through scans in reverse (newest first)
        for (i in scanArray.length() - 1 downTo 0) {
            val scan = scanArray.getJSONObject(i)
            val card = buildScanCard(scan)
            binding.historyContent.addView(card)
        }

        // Update the stat counters at the bottom
        val total    = prefs.getInt("total_scans", 0)
        val diseased = prefs.getInt("diseased_count", 0)
        val healthy  = (total - diseased).coerceAtLeast(0)
        binding.statTotal.text    = total.toString()
        binding.statDiseased.text = diseased.toString()
        binding.statHealthy.text  = healthy.toString()
    }

    // Creates one card view for a single scan entry
    private fun buildScanCard(scan: JSONObject): CardView {
        val plant      = scan.optString("plant", "Unknown")
        val disease    = scan.optString("disease", "—")
        val confidence = scan.optString("confidence", "0")
        val time       = scan.optString("time", "—")
        val gps        = scan.optString("gps", "—")
        // Healthy if disease is literally "None" (from new API) or contains "healthy"
        val isHealthy  = disease.contains("healthy", ignoreCase = true) ||
                         disease.equals("None", ignoreCase = true)

        // Outer card
        val card = CardView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).also { it.bottomMargin = dpToPx(12) }
            radius = dpToPx(16).toFloat()
            cardElevation = 0f
            setCardBackgroundColor(getColor(android.R.color.white))
        }

        // Row inside card
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
            setPadding(dpToPx(16), dpToPx(16), dpToPx(16), dpToPx(16))
        }

        // Colored dot (red = diseased, green = healthy)
        val dot = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(dpToPx(48), dpToPx(48))
            setPadding(dpToPx(8), dpToPx(8), dpToPx(8), dpToPx(8))
            setImageResource(
                if (isHealthy) R.drawable.dot_green else R.drawable.dot_red
            )
        }

        // Middle section — plant name, disease, confidence
        val middle = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f
            ).also { it.marginStart = dpToPx(12) }
        }

        val plantTv = TextView(this).apply {
            text = plant
            textSize = 16f
            setTextColor(getColor(R.color.text_dark))
            setTypeface(typeface, android.graphics.Typeface.BOLD)
        }

        val diseaseTv = TextView(this).apply {
            text = if (isHealthy) "\u2713 Healthy" else "\u26a0 $disease"
            textSize = 12f
            setTextColor(
                if (isHealthy) getColor(R.color.healthy_green)
                else getColor(R.color.disease_red)
            )
            setPadding(0, dpToPx(2), 0, 0)
        }

        // Confidence row
        val confRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dpToPx(4), 0, 0)
        }
        val confPct = TextView(this).apply {
            // confidence comes as 0.0–1.0 float, multiply to show percentage
            val pct = (confidence.toDoubleOrNull() ?: 0.0) * 100
            text = "${"%.1f".format(pct)}%"
            textSize = 11f
            setTextColor(getColor(R.color.text_dark))
            setTypeface(typeface, android.graphics.Typeface.BOLD)
        }
        val confLabel = TextView(this).apply {
            text = " confidence"
            textSize = 11f
            setTextColor(getColor(R.color.text_grey))
        }
        confRow.addView(confPct)
        confRow.addView(confLabel)

        middle.addView(plantTv)
        middle.addView(diseaseTv)
        middle.addView(confRow)

        // Right section — time and GPS
        val right = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.END
        }
        val timeTv = TextView(this).apply {
            text = time
            textSize = 11f
            setTextColor(getColor(R.color.text_grey))
        }
        val gpsTv = TextView(this).apply {
            text = gps
            textSize = 11f
            setTextColor(getColor(R.color.text_grey))
            setPadding(0, dpToPx(4), 0, 0)
        }
        right.addView(timeTv)
        right.addView(gpsTv)

        row.addView(dot)
        row.addView(middle)
        row.addView(right)
        card.addView(row)

        return card
    }

    private fun dpToPx(dp: Int): Int =
        (dp * resources.displayMetrics.density).toInt()
}
