import ssl
import argparse
import smtplib


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sender_email", type=str, default="ssohot1@gmail.com")
    parser.add_argument("--sender_password", type=str, default="hgrradecffzdwyjm")
    parser.add_argument("--receiver_email", type=str, default="ssohot1@gmail.com")
    parser.add_argument("--message", type=str, default="Done!", help="message to send")
    return parser.parse_args()


def main():
    args = parse_args()

    smtp_server = "smtp.gmail.com"
    port = 587
    context = ssl.create_default_context()

    server = smtplib.SMTP(smtp_server, port)
    server.starttls(context=context)
    server.login(args.sender_email, args.sender_password)
    server.sendmail(args.sender_email, args.receiver_email, args.message)
    server.quit()


if __name__ == "__main__":
    main()
