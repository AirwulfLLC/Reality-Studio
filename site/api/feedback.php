<?php
declare(strict_types=1);

/**
 * studio.aertak.com/api/feedback.php: feedback from Aertak Reality Studio. A title, a description
 * and, if the user ticked them, a zip of logs and machine info. Kept in data/feedback/, emailed
 * with the zip, and posted as a GitHub issue (title and description only).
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
$zip = $_FILES['report'] ?? null;
if ($zip !== null && ($zip['error'] !== UPLOAD_ERR_OK || $zip['size'] > MAX_ZIP
        || file_get_contents($zip['tmp_name'], false, null, 0, 4) !== "PK\x03\x04")) {
    answer(422, ['ok' => false, 'error' => 'report']);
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
    'version' => $version, 'machine' => $machine,
], JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT)) !== false;
$zipData = $zip !== null ? (string) file_get_contents($zip['tmp_name']) : '';
if ($zipData !== '') {
    $saved = @file_put_contents($dir . "/$id.zip", $zipData) !== false && $saved;
}

// The public issue: title and description only.
$issue = null;
if (($settings['github_token'] ?? '') !== '' && function_exists('curl_init')) {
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
            'body' => $description . "\n\n---\nSent from Aertak Reality Studio" . ($version !== '' ? " $version" : '')
                . " (report $id)",
            'labels' => ['feedback'],
        ]),
    ]);
    $made = json_decode((string) curl_exec($curl), true);
    if (curl_getinfo($curl, CURLINFO_RESPONSE_CODE) === 201 && is_array($made)) {
        $issue = $made['html_url'] ?? null;
    } else {
        error_log('AERTAK feedback: GitHub issue not made for ' . $id);
    }
    curl_close($curl);
}

// The email: everything, with the zip.
$from = (string) ($settings['mail_from'] ?? '');
$to = (string) ($settings['mail_to'] ?? '');
$boundary = 'aertak-' . bin2hex(random_bytes(8));
$body = "Feedback from Aertak Reality Studio $version (report $id)\n\n"
    . ($email !== '' ? "From: $email (reply to this address)\n" : '') . ($issue !== null ? "Issue: $issue\n" : '')
    . "\nTitle: $title\n\n$description\n\n--- Machine ---\n" . ($machine !== '' ? $machine : '(not included)') . "\n";
$mime = "--$boundary\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: base64\r\n\r\n"
    . chunk_split(base64_encode($body)) . "\r\n";
if ($zipData !== '') {
    $mime .= "--$boundary\r\nContent-Type: application/zip; name=\"aertak-$id.zip\"\r\n"
        . "Content-Transfer-Encoding: base64\r\nContent-Disposition: attachment; filename=\"aertak-$id.zip\"\r\n\r\n"
        . chunk_split(base64_encode($zipData)) . "\r\n";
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
