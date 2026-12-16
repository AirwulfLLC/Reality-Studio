<?php
declare(strict_types=1);

/**
 * studio.aertak.com/api/feedback.php: feedback from Aertak Reality Studio. A title, a description
 * and, if the user included them, pictures (WebP), a zip of logs and machine info. Kept in
 * data/feedback/, emailed with the files, and posted as a GitHub issue with the logs and machine info
 * written in it. GitHub has no API for pictures in issues: they are put in reports/<id>/ on this site.
 * Studio up to 0.2.10 promised that logs and machine info stay private: only reports sent with
 * public=1 show them. The sender, a code for the computer, is also a label: it groups its issues.
 * The email address is never on the issue.
 *
 * Settings, outside the website in ~/.aertak-feedback.php:
 *   <?php return ['github_token' => 'github_pat_...', 'github_repo' => 'MiroRavaProj/Aertak-Reality-Studio',
 *                 'mail_token' => '...', 'mailbox' => 'AC...', 'mail_to' => '...', 'mail_from' => '...'];
 * The GitHub token needs only "Issues: write" on that repository. The email goes out through the
 * Hostinger Mail API as the mailbox (mail_token, mailbox) so it is not taken for spam; without them,
 * through PHP's mail(). Without mail_to and mail_from, aertak.com's contact form addresses are used.
 * Answers JSON.
 */

$home = getenv('HOME') ?: dirname(__DIR__, 5);
$settings = is_file("$home/.aertak-feedback.php") ? (array) include "$home/.aertak-feedback.php" : [];
$site = dirname(__DIR__, 2) . '/inc/config.php';  // aertak.com, whose public_html holds this site
$settings += is_file($site) ? array_intersect_key((array) include $site, ['mail_to' => 1, 'mail_from' => 1]) : [];

const MAX_ZIP = 8 * 1024 * 1024;
const MAX_ISSUE = 64000;  // characters; GitHub takes 65536
const MAX_PICTURE = 2 * 1024 * 1024;
const MAX_PICTURES = 4;
const RATE_LIMIT = 10;  // reports per IP per hour

function answer(int $status, array $body): never
{
    http_response_code($status);
    header('Content-Type: application/json; charset=utf-8');
    header('Cache-Control: no-store');
    echo json_encode($body, JSON_UNESCAPED_SLASHES);
    exit;
}

/** Text with control characters removed (newlines and tabs kept when $lines). */
function text(string $value, int $max, bool $lines = false): string
{
    $pattern = $lines ? '/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/u' : '/[\x00-\x1F\x7F]/u';
    return mb_substr(trim(preg_replace($pattern, ' ', $value) ?? ''), 0, $max);
}

if (($_SERVER['REQUEST_METHOD'] ?? '') !== 'POST') {
    header('Allow: POST');
    answer(405, ['ok' => false, 'error' => 'method']);
}
$title = text((string) ($_POST['title'] ?? ''), 200);
$description = text((string) ($_POST['description'] ?? ''), 20000, true);
$email = text((string) ($_POST['email'] ?? ''), 200);
$version = text((string) ($_POST['version'] ?? ''), 40);
$machine = text((string) ($_POST['machine'] ?? ''), 20000, true);
if ($title === '' || $description === '' || ($email !== '' && !filter_var($email, FILTER_VALIDATE_EMAIL))) {
    answer(422, ['ok' => false, 'error' => 'invalid']);
}
$public = ($_POST['public'] ?? '') === '1';
$sender = $public && preg_match('/^PC-[0-9A-F]{8}$/D', (string) ($_POST['sender'] ?? '')) === 1 ? $_POST['sender'] : '';
$zip = $_FILES['report'] ?? null;
if ($zip !== null && ($zip['error'] !== UPLOAD_ERR_OK || $zip['size'] > MAX_ZIP
        || file_get_contents($zip['tmp_name'], false, null, 0, 4) !== "PK\x03\x04")) {
    answer(422, ['ok' => false, 'error' => 'report']);
}
$pictures = [];
for ($n = 1; $n <= MAX_PICTURES; $n++) {
    $file = $_FILES["picture$n"] ?? null;
    if ($file === null) {
        continue;
    }
    $data = $file['error'] === UPLOAD_ERR_OK && $file['size'] <= MAX_PICTURE ? (string) file_get_contents($file['tmp_name']) : '';
    if (substr($data, 0, 4) !== 'RIFF' || substr($data, 8, 4) !== 'WEBP' || @getimagesizefromstring($data) === false) {
        answer(422, ['ok' => false, 'error' => 'picture']);
    }
    $pictures["picture$n.webp"] = $data;
}

/** The logs in the zip, by name, as text. */
function logs(string $path): array
{
    $zip = class_exists('ZipArchive') ? new ZipArchive() : null;
    if ($zip === null || $zip->open($path) !== true) {
        error_log('AERTAK feedback: a zip of logs could not be read');
        return [];
    }
    $found = [];
    for ($k = 0; $k < min($zip->numFiles, 10); $k++) {
        $about = $zip->statIndex($k);
        if ($about !== false && $about['size'] <= 4 * 1024 * 1024 && preg_match('/^[\w-]+\.log$/D', $about['name']) === 1) {
            $log = preg_replace(['/\r\n?/', '/\x1B\[[0-9;]*[A-Za-z]/', '/[\x00-\x08\x0B-\x1F\x7F]/'], ["\n", '', ' '],
                mb_scrub((string) $zip->getFromIndex($k), 'UTF-8'));
            $found[$about['name']] = trim((string) $log);
        }
    }
    $zip->close();
    return array_filter($found, fn($log) => $log !== '');
}

/** A folded section of the issue. A long text keeps its start and, mostly, its end, where errors are. */
function folded(string $title, string $text, int $max): string
{
    $text = str_replace('~~~', '---', $text);
    $length = mb_strlen($text);
    if ($length > $max) {
        $start = intdiv($max, 5);
        $text = mb_substr($text, 0, $start) . "\n\n[... " . ($length - $max) . " characters left out ...]\n\n"
            . mb_substr($text, $start - $max);
    }
    return "\n\n<details><summary>$title</summary>\n\n~~~text\n$text\n~~~\n\n</details>";
}

// Rate limit and storage in data/ (blocked from the web by data/.htaccess).
$dir = __DIR__ . '/../data/feedback';
if (!is_dir($dir . '/rate')) {
    @mkdir($dir . '/rate', 0750, true);
}
$now = time();
$rateFile = $dir . '/rate/' . hash('sha256', $_SERVER['REMOTE_ADDR'] ?? '') . '.json';
$handle = @fopen($rateFile, 'c+');
if ($handle !== false) {
    flock($handle, LOCK_EX);
    $stored = json_decode((string) stream_get_contents($handle), true);
    $recent = array_values(array_filter(is_array($stored) ? $stored : [], fn($t) => is_int($t) && $t > $now - 3600));
    if (count($recent) >= RATE_LIMIT) {
        fclose($handle);
        answer(429, ['ok' => false, 'error' => 'rate']);
    }
    $recent[] = $now;
    ftruncate($handle, 0);
    rewind($handle);
    fwrite($handle, json_encode($recent));
    fclose($handle);
}

$id = date('Ymd-His', $now) . '-' . bin2hex(random_bytes(3));
$saved = @file_put_contents($dir . "/$id.json", json_encode([
    'time' => date('c', $now), 'title' => $title, 'description' => $description, 'email' => $email,
    'version' => $version, 'sender' => $sender, 'machine' => $machine,
], JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT)) !== false;
$zipData = $zip !== null ? (string) file_get_contents($zip['tmp_name']) : '';
if ($zipData !== '') {
    $saved = @file_put_contents($dir . "/$id.zip", $zipData) !== false && $saved;
}
foreach ($pictures as $name => $data) {
    $saved = @file_put_contents($dir . "/$id-$name", $data) !== false && $saved;
}

// The public issue.
$issue = null;
if (($settings['github_token'] ?? '') !== '' && function_exists('curl_init')) {
    $attached = '';
    $folder = __DIR__ . "/../reports/$id";
    if ($public) {
        if ($pictures !== [] && !@mkdir($folder, 0755, true)) {
            error_log('AERTAK feedback: no folder for the pictures of ' . $id);
        }
        foreach ($pictures as $name => $data) {
            if (@file_put_contents("$folder/$name", $data) !== false) {
                $attached .= "\n\n![Picture](https://studio.aertak.com/reports/$id/$name)";
            }
        }
        $attached .= $machine !== '' ? folded('Computer', $machine, 4000) : '';
        $logs = $zip !== null ? logs($zip['tmp_name']) : [];
        uasort($logs, fn($a, $b) => mb_strlen($a) <=> mb_strlen($b));  // what the short ones leave goes to the long
        $room = MAX_ISSUE - mb_strlen($description . $attached);
        $left = count($logs);
        foreach ($logs as $name => $log) {
            $section = folded($name, $log, intdiv($room, $left--) - 200);
            $attached .= $section;
            $room -= mb_strlen($section);
        }
    }
    $curl = curl_init('https://api.github.com/repos/' . ($settings['github_repo'] ?? 'MiroRavaProj/Aertak-Reality-Studio') . '/issues');
    curl_setopt_array($curl, [
        CURLOPT_POST => true,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT => 15,
        CURLOPT_HTTPHEADER => [
            'Accept: application/vnd.github+json', 'User-Agent: aertak-feedback',
            'Authorization: Bearer ' . $settings['github_token'], 'X-GitHub-Api-Version: 2022-11-28',
        ],
        CURLOPT_POSTFIELDS => json_encode([
            'title' => $title,
            'body' => $description . $attached . "\n\n---\nSent from Aertak Reality Studio" . ($version !== '' ? " $version" : '')
                . ($sender !== '' ? ", computer $sender" : '') . " (report $id)",
            'labels' => $sender !== '' ? ['feedback', $sender] : ['feedback'],
        ]),
    ]);
    $made = json_decode((string) curl_exec($curl), true);
    if (curl_getinfo($curl, CURLINFO_RESPONSE_CODE) === 201 && is_array($made)) {
        $issue = $made['html_url'] ?? null;
    } else {
        error_log('AERTAK feedback: GitHub issue not made for ' . $id);
        foreach (array_keys($pictures) as $name) {
            @unlink("$folder/$name");
        }
        @rmdir($folder);
    }
    curl_close($curl);
}

// The email: everything, with the zip.
$from = (string) ($settings['mail_from'] ?? '');
$to = (string) ($settings['mail_to'] ?? '');
$boundary = 'aertak-' . bin2hex(random_bytes(8));
$body = "Feedback from Aertak Reality Studio $version (report $id)\n\n"
    . ($email !== '' ? "From: $email (reply to this address)\n" : '') . ($issue !== null ? "Issue: $issue\n" : '')
    . ($sender !== '' ? "Computer: $sender\n" : '')
    . "\nTitle: $title\n\n$description\n\n--- Machine ---\n" . ($machine !== '' ? $machine : '(not included)') . "\n";
$mime = "--$boundary\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: base64\r\n\r\n"
    . chunk_split(base64_encode($body)) . "\r\n";
if ($zipData !== '') {
    $mime .= "--$boundary\r\nContent-Type: application/zip; name=\"aertak-$id.zip\"\r\n"
        . "Content-Transfer-Encoding: base64\r\nContent-Disposition: attachment; filename=\"aertak-$id.zip\"\r\n\r\n"
        . chunk_split(base64_encode($zipData)) . "\r\n";
}
foreach ($pictures as $name => $data) {
    $mime .= "--$boundary\r\nContent-Type: image/webp; name=\"$name\"\r\n"
        . "Content-Transfer-Encoding: base64\r\nContent-Disposition: attachment; filename=\"$name\"\r\n\r\n"
        . chunk_split(base64_encode($data)) . "\r\n";
}
$mime .= "--$boundary--\r\n";
$headers = [
    'From' => 'AERTAK <' . $from . '>',
    'MIME-Version' => '1.0',
    'Content-Type' => "multipart/mixed; boundary=\"$boundary\"",
    'X-Mailer' => 'AERTAK feedback',
];
if ($email !== '') {
    $headers['Reply-To'] = $email;
}
$subject = "[Aertak feedback] $title";
$sent = false;
if (($settings['mail_token'] ?? '') !== '' && ($settings['mailbox'] ?? '') !== '' && $to !== '' && function_exists('curl_init')) {
    $message = ['to' => [$to], 'subject' => $subject, 'text' => $body, 'displayName' => 'Aertak feedback'];
    if ($zipData !== '') {
        $message['attachments'] = [['filename' => "aertak-$id.zip", 'content' => base64_encode($zipData),
            'contentType' => 'application/zip']];
    }
    foreach ($pictures as $name => $data) {
        $message['attachments'][] = ['filename' => $name, 'content' => base64_encode($data), 'contentType' => 'image/webp'];
    }
    $curl = curl_init('https://api.mail.hostinger.com/api/v1/mailboxes/' . rawurlencode($settings['mailbox']) . '/send');
    curl_setopt_array($curl, [
        CURLOPT_POST => true,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT => 30,
        CURLOPT_HTTPHEADER => ['Content-Type: application/json', 'Authorization: Bearer ' . $settings['mail_token']],
        CURLOPT_POSTFIELDS => json_encode($message, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES),
    ]);
    $reply = (string) curl_exec($curl);
    $sent = curl_getinfo($curl, CURLINFO_RESPONSE_CODE) === 204;
    curl_close($curl);
    if (!$sent) {
        error_log('AERTAK feedback: Mail API did not send ' . $id . ': ' . substr($reply, 0, 200));
    }
}
$sent = $sent || $to !== '' && $from !== '' && @mail($to, mb_encode_mimeheader($subject, 'UTF-8', 'B', "\r\n"),
    $mime, $headers, '-f' . $from);

if (!$sent && !$saved && $issue === null) {
    answer(500, ['ok' => false, 'error' => 'server']);
}
answer(200, ['ok' => true, 'id' => $id, 'issue' => $issue]);
