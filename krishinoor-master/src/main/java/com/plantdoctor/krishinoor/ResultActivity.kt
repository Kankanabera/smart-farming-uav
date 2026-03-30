package com.plantdoctor.krishinoor

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.graphics.BitmapFactory
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.NotificationCompat
import com.plantdoctor.krishinoor.databinding.ActivityResultBinding
import com.plantdoctor.krishinoor.R
import org.json.JSONObject
import org.json.JSONArray
import java.io.File

class ResultActivity : AppCompatActivity() {

    private lateinit var binding: ActivityResultBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityResultBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val jsonStr   = intent.getStringExtra("json_response") ?: return
        val timestamp = intent.getStringExtra("timestamp") ?: ""
        val lat       = intent.getDoubleExtra("latitude", 0.0)
        val lng       = intent.getDoubleExtra("longitude", 0.0)

        displayResults(jsonStr, timestamp, lat, lng)
        loadPreview()

        binding.backBtn.setOnClickListener { finish() }
        binding.newScanBtn.setOnClickListener { finish() }
    }

    private fun displayResults(jsonStr: String, timestamp: String,
                               lat: Double, lng: Double) {
        val json = JSONObject(jsonStr)

        // BUG 1 FIX: API returns "plant" not "plant_name"
        val plantName       = json.optString("plant", "Unknown")

        // BUG 2 FIX: Read BOTH disease and status fields
        val disease         = json.optString("disease", "")
        val status          = json.optString("status", "")
        val decision        = json.optString("decision", "\u2014")
        val gridCoord       = json.optString("grid_coordinate", latLonToGrid(lat, lng))

        // Confidence: API sends 0.0\u20131.0, multiply by 100 for display
        val confidenceFloat = json.optDouble("confidence", 0.0)
        val confidencePct   = (confidenceFloat * 100).toInt()

        // Healthy check: look at BOTH status AND disease fields
        val isHealthy = status.contains("healthy", ignoreCase = true)
                     || disease.contains("healthy", ignoreCase = true)

        // Plant name & confidence
        binding.plantNameText.text     = plantName
        binding.confidenceText.text    = "Confidence: $confidencePct%"
        binding.confidenceBar.progress = confidencePct

        // Disease status badge
        if (isHealthy) {
            binding.diseaseText.text = "\u2705 Healthy Plant"
            binding.diseaseText.setTextColor(getColor(R.color.healthy_green))
            binding.statusBadge.text = "HEALTHY"
            binding.statusBadge.setBackgroundColor(getColor(R.color.healthy_green))
            binding.statusBadge.setTextColor(getColor(R.color.white))
            binding.statusIcon.text = "\u2705"
        } else {
            // Show actual disease name (not just "Diseased")
            val displayDisease = if (disease.isNotEmpty()) disease else "Disease Detected"
            binding.diseaseText.text = "\u26a0\ufe0f $displayDisease"
            binding.diseaseText.setTextColor(getColor(R.color.disease_red))
            binding.statusBadge.text = "DISEASED"
            binding.statusBadge.setBackgroundColor(getColor(R.color.disease_red))
            binding.statusBadge.setTextColor(getColor(R.color.white))
            binding.statusIcon.text = "\u26a0\ufe0f"
        }

        // Decision card
        binding.decisionText.text = "\uD83D\uDCCB Decision: $decision"

        // BUG 3 FIX: Only show GPS when we have a real location
        val hasGps = !(lat == 0.0 && lng == 0.0)
        if (hasGps) {
            binding.gpsText.visibility  = android.view.View.VISIBLE
            binding.gridText.visibility = android.view.View.VISIBLE
            binding.gpsText.text  = "\uD83D\uDCCD Lat: ${"%.5f".format(lat)}\u00b0   Lon: ${"%.5f".format(lng)}\u00b0"
            binding.gridText.text = "\uD83D\uDDFA\uFE0F Grid: $gridCoord"
        } else {
            binding.gpsText.visibility  = android.view.View.GONE
            binding.gridText.visibility = android.view.View.GONE
        }

        binding.timeText.text = "\uD83D\uDD50 $timestamp"

        // Pass correct disease string to getSolution
        binding.solutionText.text = getSolution(if (isHealthy) "healthy" else disease)

        saveToHistory(plantName, disease, timestamp, lat, lng, gridCoord, confidenceFloat)
        sendNotification(plantName, disease, isHealthy)
    }

    private fun latLonToGrid(lat: Double, lng: Double): String {
        val latDir = if (lat >= 0) "N" else "S"
        val lonDir = if (lng >= 0) "E" else "W"
        return "$latDir${"%.3f".format(Math.abs(lat))}\u00b0" +
                " $lonDir${"%.3f".format(Math.abs(lng))}\u00b0"
    }

    private fun getSolution(disease: String): String = when {
        disease.contains("blight",   true) ->
            "\u2022 Remove infected leaves immediately\n" +
            "\u2022 Apply copper-based fungicide every 7 days\n" +
            "\u2022 Avoid overhead watering\n" +
            "\u2022 Improve air circulation\n" +
            "\u2022 Destroy infected plant material"
        disease.contains("rust",     true) ->
            "\u2022 Apply sulfur-based fungicide\n" +
            "\u2022 Remove and destroy infected material\n" +
            "\u2022 Avoid wetting foliage\n" +
            "\u2022 Plant resistant varieties next season\n" +
            "\u2022 Spray neem oil as preventive measure"
        disease.contains("mildew",   true) ->
            "\u2022 Apply neem oil or potassium bicarbonate\n" +
            "\u2022 Increase air circulation\n" +
            "\u2022 Reduce humidity near plants\n" +
            "\u2022 Avoid overhead irrigation\n" +
            "\u2022 Prune dense foliage"
        disease.contains("spot",     true) ->
            "\u2022 Apply copper fungicide weekly\n" +
            "\u2022 Remove infected leaves carefully\n" +
            "\u2022 Avoid splashing water on leaves\n" +
            "\u2022 Maintain proper plant spacing\n" +
            "\u2022 Mulch to prevent soil splash"
        disease.contains("mosaic",   true) ->
            "\u2022 No chemical cure \u2014 act fast!\n" +
            "\u2022 Remove infected plants immediately\n" +
            "\u2022 Control aphid/insect population\n" +
            "\u2022 Use virus-free certified seeds\n" +
            "\u2022 Disinfect tools between plants"
        disease.contains("healthy",  true) ||
        disease.equals("None",       true) ->
            "\u2705 Your plant is healthy!\n\n" +
            "\u2022 Maintain regular watering schedule\n" +
            "\u2022 Balanced NPK fertilization\n" +
            "\u2022 Monitor weekly for early signs\n" +
            "\u2022 Ensure proper field drainage\n" +
            "\u2022 Keep field clean of weeds"
        else ->
            "\u2022 Consult local agricultural officer\n" +
            "\u2022 Remove severely infected parts\n" +
            "\u2022 Apply broad-spectrum fungicide\n" +
            "\u2022 Monitor surrounding plants\n" +
            "\u2022 Ensure proper field drainage"
    }

    private fun saveToHistory(plant: String, disease: String, time: String,
                              lat: Double, lng: Double, grid: String,
                              confidenceFloat: Double) {
        val prefs  = getSharedPreferences("plant_doctor", MODE_PRIVATE)
        val editor = prefs.edit()

        // Update counters
        val total     = prefs.getInt("total_scans", 0) + 1
        val isHealthy = disease.contains("healthy", true) || disease.equals("None", true)
        editor.putInt("total_scans", total)
        if (!isHealthy) {
            editor.putInt("diseased_count", prefs.getInt("diseased_count", 0) + 1)
        }

        val gpsStr = "\uD83D\uDCCD ${"%.5f".format(lat)}, ${"%.5f".format(lng)}"

        // Keep legacy single-item keys (for backward compatibility)
        editor.putString("last_plant",   plant)
        editor.putString("last_disease", disease)
        editor.putString("last_time",    time)
        editor.putString("last_gps",     gpsStr)
        editor.putString("last_grid",    "\uD83D\uDDFA\uFE0F $grid")

        // Append this scan to the full history array (used by HistoryActivity)
        val existingJson = prefs.getString("scan_history_array", "[]")
        val scanArray    = JSONArray(existingJson)
        val scanEntry    = JSONObject().apply {
            put("plant",      plant)
            put("disease",    disease)
            put("confidence", confidenceFloat.toString())   // e.g. "0.91"
            put("time",       time)
            put("gps",        gpsStr)
            put("grid",       grid)
        }
        scanArray.put(scanEntry)

        // Keep history to last 50 scans to avoid unbounded growth
        val trimmed = if (scanArray.length() > 50) {
            val trimmedArr = JSONArray()
            for (i in scanArray.length() - 50 until scanArray.length())
                trimmedArr.put(scanArray.get(i))
            trimmedArr
        } else scanArray

        editor.putString("scan_history_array", trimmed.toString())
        editor.apply()
    }

    private fun loadPreview() {
        val f = File(cacheDir, "scan_preview.jpg")
        if (f.exists())
            binding.previewImage.setImageBitmap(BitmapFactory.decodeFile(f.absolutePath))
    }

    private fun sendNotification(plantName: String, disease: String, isHealthy: Boolean) {
        val channelId = "plant_doctor_alerts"
        val manager   = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        manager.createNotificationChannel(
            NotificationChannel(channelId, "Plant Alerts", NotificationManager.IMPORTANCE_HIGH)
        )
        val title = if (isHealthy) "\u2705 Plant is Healthy!" else "\u26a0\ufe0f Disease Detected!"
        val msg   = if (isHealthy)
            "$plantName looks healthy \u2014 no action needed."
        else "$plantName: $disease found. Open app for treatment."

        manager.notify(
            System.currentTimeMillis().toInt(),
            NotificationCompat.Builder(this, channelId)
                .setSmallIcon(android.R.drawable.ic_dialog_info)
                .setContentTitle(title)
                .setContentText(msg)
                .setStyle(NotificationCompat.BigTextStyle().bigText(msg))
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setAutoCancel(true)
                .build()
        )
    }
}
